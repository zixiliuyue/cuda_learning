# CUDA 进阶专题：FSDP 到 FSDP2-DTensor 架构演进剖析

> 导航：[本天实验](./README.md) · [Day 74 3D/4D 混合并行](../day74_3d_parallel/CUDA-专题-3D与4D混合并行硬件拓扑映射法则.md) · [Day 76 Megatron 架构](../day76_megatron/CUDA-进阶专题-Megatron-LM工业级架构与DistributedOptimizer.md) · [Day 78 计算通信重叠](../day78_overlap/CUDA-进阶专题-计算通信重叠极限艺术与SM抢占治理.md)

---

## 一、FSDP1 `FlatParameter` 的四大历史痛点

早期 PyTorch FSDP1 为合并单层内所有参数的通信，把模块内参数暴力拼接成一根 1D `FlatParameter` 再等长硬切：

```text
FSDP1 FlatParameter（破坏原始张量边界）：
  [ W_q | W_k | W_v | W_o | pad ] ──1D硬切──▶ Rank 1 拿到 [ W_q后半 + W_k前半 ] ← 跨参数撕裂！
```

这引发了四大工程顽疾：
1. **LoRA / 混合冻结噩梦**：整根 `FlatParameter` 强制统一 `requires_grad` 与 `dtype`，在冻结底座上插 LoRA 或混用 FP8 需依赖脆弱的 `use_orig_params=True` 补丁；
2. **Checkpoint 重切复杂**：单卡碎片横跨多个权重，跨集群扩缩容加载必须复杂拼装与偏移映射；
3. **`torch.compile` 频繁断图**：运行时 Python Hook 动态篡改 `param.data` 底层指针，破坏 TorchDynamo 静态图追踪；
4. **`record_stream` 碎片 OOM**：用 `record_stream(comm_stream)` 延长跨流缓冲寿命会阻碍 CUDA 缓存分配器及时复用，造成 **20%–40% 虚假显存膨胀**。

---

## 二、FSDP2（`fully_shard` + `DTensor`）架构革命

PyTorch 2.4+ **FSDP2** 彻底废除 `FlatParameter`，转向 **Per-Parameter Dim-0 Sharding（逐参数第 0 维分片）** 与原生 **`DTensor`** 抽象：每个权重保持独立 `DTensor(placement=Shard(0))`，就地变换、不包裹模块壳、不改 `state_dict` 键名！

| 维度 | FSDP1 (`FlatParameter`) | FSDP2 (`fully_shard` + `DTensor`) |
| :--- | :--- | :--- |
| **LoRA / 冻结 / FP8 混精度** | 易冲突，依赖 hack | **原生一等公民**：逐参数自由配置 `requires_grad` / `dtype` |
| **分布式 Checkpoint (DCP)** | 跨权重碎片重切难 | **零通信原生直存/直载**，弹性 64→128 卡无痛恢复 |
| **`torch.compile` 融合** | Python Hook 致断图 | **全图捕获**：通信入图由 Inductor 自动重排、融合与预取 |
| **显存确定性** | `record_stream` 碎片 OOM | **零 `record_stream`**：显式 CUDA Event 同步，显存紧致确定 |

- **灵魂问题：不拼 `FlatParameter`，通信会变碎吗？**  
  **不会！** FSDP2 把通信合并从静态数据结构下沉到了运行时 **Communication Coalescing**：进入单个 `fully_shard` 层前，运行时隐式把本层多个独立 `DTensor` 分片打包进临时连续缓冲，发起**单次大块 `AllGather`**，完成后零拷贝切回独立视图——对外极简干净，对内满带宽！
- **原生态 2D 并行（FSDP2 + TP）**：基于 2D `DeviceMesh((num_nodes, 8), ("dp", "tp"))`，先沿机内 `tp` 切列/行并行，再沿跨机 `dp` 调 `fully_shard`，权重自动成为 `placements=(Shard(0), Shard(1))` 的 2D `DTensor`！

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

mesh_2d = init_device_mesh("cuda", (num_nodes, 8), mesh_dim_names=("dp", "tp"))
mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for layer in model.layers:
    parallelize_module(layer.mlp, mesh_2d["tp"], {"w1": ColwiseParallel(), "w2": RowwiseParallel()})
    fully_shard(layer, mesh=mesh_2d["dp"], mp_policy=mp_policy, reshard_after_forward=True)
fully_shard(model, mesh=mesh_2d["dp"], mp_policy=mp_policy)
```

---

## 三、HSDP（Hybrid Sharded Data Parallel）：把 AllGather 锁死机内

纯 FSDP 跨多机（如 16 机 = 128 卡）每层每微批都要跨低速 IB 全量 `AllGather` 权重（$3 m \Psi$ 压爆网卡）。**HSDP** 借助 2D `DeviceMesh((num_nodes, 8), ("replicate", "shard"))` 将全分片限死在**机内 8 卡 NVLink**，跨机退化为低频 DDP：

```text
机内 8 卡 (NVLink 900 GB/s): ──▶ FSDP2 Sharding (高频 AllGather + ReduceScatter)
跨机 N 机 (IB NDR 50 GB/s) : ──▶ DDP Replicate  (仅梯度累积末步 1 次 1/8 分片 AllReduce!)
```

| 指标（设每步 $m$ 微批，16 机 128 卡） | 纯 FSDP（跨 16 机全分片） | HSDP（机内 8 卡分片 × 跨 16 机复制） |
| :--- | :---: | :---: |
| 静态显存缩减 | $1/128$ | $1/8$（7B–30B 模型完全够用） |
| 跨机 IB 通信总量 / 步 | **$3 m \Psi$** | **$2 \Psi / 8$**（压力骤降数十倍！） |

---

## 四、高频面试追问（Interview Follow-ups）

1. **Q：FSDP2 的 `reshard_after_forward=True` vs `False` 区别？**  
   A：`True` 等价 **ZeRO-3**（前向完即释权重，每步通信 $3\Psi$，最省显存）；`False` 等价 **ZeRO-2**（完整权重留到反向完再释，通信降为 $2\Psi$，显存富余时显著提速）。
2. **Q：FSDP2 梯度累积如何避免每个微批都做跨卡梯度同步？**  
   A：在前 $m-1$ 微批调用 `model.set_requires_gradient_sync(False)`（类似 DDP `no_sync`），跳过 `ReduceScatter` 在本地累加梯度；第 $m$ 微批设为 `True` 触发一次归约。
3. **Q：为何超小微批下 FSDP2 开了 Prefetch 依然通信暴露？**  
   A：预取要求 $T_{\text{comp}}(l) \ge T_{\text{AllGather}}(l+1)$；微批太小时单层算力沦为 Memory-Bound（如仅 0.3 ms），远小于跨机 IB 拉大层权重的 3+ ms，需改用 HSDP 或增大微批。
