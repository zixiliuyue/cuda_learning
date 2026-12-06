# CUDA 进阶专题：MoE 专家并行 AllToAll 瓶颈与 GroupedGEMM

> 导航：[本天实验](./README.md) · [Day 70 张量并行](../day70_tensor_parallel/CUDA-进阶专题-Megatron张量并行数学等价与通信消除.md) · [Day 74 3D/4D 混合并行](../day74_3d_parallel/CUDA-专题-3D与4D混合并行硬件拓扑映射法则.md)

---

## 一、Expert Parallelism 与 All-to-All 通信瓶颈建模

在超大 MoE 中，专家沿 **EP（Expert Parallel）** 分散至 $E_P$ 张卡（每卡 $E/E_P$ 个本地专家），每层前向与反向各需 **2 次 `All-to-All`**（Dispatch + Combine）：

```text
Token [T, h] ─▶ Router(Top-k) ─▶ Local Permute ─▶ [AllToAll Dispatch]
             ─▶ Local Experts (GroupedGEMM) ─▶ [AllToAll Combine] ─▶ Unpermute & Weighted Sum
```

设单卡本地 token 数 $T = b s$、隐藏维 $h$、top-$k$、BF16（2 Bytes）。均衡时每 token 有 $\frac{E_P-1}{E_P}$ 发往远端卡，**单层前+反（4 次 All-to-All）单卡总外发流量**：
$$V_{\text{MoE, layer}} = 4 \cdot \frac{E_P - 1}{E_P} \cdot k T h \cdot 2 = 8\frac{E_P - 1}{E_P} k T h \text{ Bytes}$$

**三大痛点**：① 流量随 top-$k$ 线性膨胀（$k=8$ 时极大）；② `AllToAllV` 变长通信前需先同步 `send/recv_splits` 元数据，易引入隐式 CPU-GPU 同步；③ 跨机多对多突发流量触发 IB/RoCE Incast 拥塞。
> **DeepSeek-V3 拓扑绝招——Node-Limited Routing**：强制每个 token 选出的 top-$k$（如 $k=8$）专家最多分布在 $M$ 个物理节点内（如 $M=4$）。跨机 IB 流量从 $O(k)$ 硬砍至 $O(M)$，入机后再经 NVLink 扇出至目标专家。

---

## 二、负载均衡：Auxiliary Loss vs DeepSeek 无辅助损失偏置

路由缺乏约束会演变为**马太效应坍塌**：热门专家过载拖垮整步长尾延迟甚至 OOM，冷门卡空转。

### 2.1 经典 Auxiliary Loss 的两难困境
$$\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^{E} f_i P_i$$
（$f_i$ 实际路由比例，$P_i$ 平均门控概率）。$\alpha$ 过大则辅助梯度**干扰主语言模型 Loss 导致 PPL 变差**；$\alpha$ 过小则压不住失衡。

### 2.2 DeepSeek Auxiliary-Loss-Free Load Balancing
为每个专家维护**不可微动态偏置 $b_i$**，实现路由决策与权重加权的彻底解耦：
- **Top-$k$ 选择带偏置**：按 $s_{i,t} + b_i$ 选出 top-$k$ 专家；
- **输出合并用纯分数**：加权仍乘原始 $s_{i,t}$（不含 $b_i$），对主 Loss **零梯度干扰**；
- **步末动态微调**：统计负载，超载则 $b_i \leftarrow b_i - \gamma$，欠载则 $b_i \leftarrow b_i + \gamma$（$\gamma \approx 0.001$）。

```python
# DeepSeek Auxiliary-Loss-Free 路由与偏置更新核心逻辑
scores = torch.sigmoid(router_logits.float())              # [T, E] FP32 路由亲和度
_, topk_idx = torch.topk(scores + expert_bias, k=top_k, dim=-1)  # 仅选路加不可微 bias
topk_weights = scores.gather(-1, topk_idx)                 # 合并权重用纯净 scores！
topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
# 步末无梯度更新: expert_bias += gamma * torch.sign(mean_load - actual_load)
```

| 均衡方案 | 主 Loss 梯度干扰 | 负载均衡度 | 工程地位 |
| :--- | :---: | :---: | :--- |
| Auxiliary Loss | 有（$\alpha$ 敏感） | 中等 | 经典基线 |
| **Aux-Loss-Free (DeepSeek)** | **完全无干扰** | **极高** | 现代超大规模 MoE 标配 |

---

## 三、Token Dropping vs Dropless（MegaBlocks）与 Grouped GEMM

早期 Switch/GShard 用 **Capacity Factor ($C_f$)** 限定每专家固定容量 $C = \lceil \frac{Tk}{E} C_f \rceil$ 以调用规则 `bmm`：超出 $C$ 直接 **Token Dropping** 损精度，不足 $C$ 填零 **Padding** 浪费算力。

**MegaBlocks（Dropless MoE）** 将变长 token 紧凑重排为块稀疏矩阵乘（无丢弃、无填零），底层由 **Grouped GEMM** 统一执行。为什么绝不能 `for` 循环逐专家调 `cuBLAS GEMM`？

```text
❌ For-Loop 调 32 次 cuBLAS GEMM（Launch 开销大 + 严重尾效应）：
   SMs: [Exp0: 2 SM 忙, 130 SM 闲] ─(Launch间隙)─▶ [Exp1: 30 SM 忙, 102 SM 闲] ─▶ ...

✅ Grouped GEMM（Single Persistent Kernel，跨专家动态 Tile 调度）：
   SMs: [====== Exp0 Tiles | Exp1 Tiles | Exp2 Tiles | ... | Exp31 Tiles ======]
   1 次 Launch + 设备端 offsets 数组（零 CPU 同步！）直接打满全卡 132 个 SM！
```

配合 `fused_permute / unpermute` 将离散 token 连续打包，再由 CUTLASS / Hopper WGMMA Grouped GEMM 一次性吞下所有不规则 $M_i$，算力利用率飙升 2×–4×。

---

## 四、高频面试追问（Interview Follow-ups）

1. **Q：MoE 的 All-to-All 怎么与计算重叠？**  
   A：单微批内强依赖，工业界用 **微批切分 / DualPipe**：将前向微批与反向微批（或两个子微批）交叉排布，用子块 A 的 Attention/Dense 计算掩盖子块 B 的 All-to-All（如 DeepEP 借助 NVSHMEM IBGDA 绕过 CPU 由 SM 直接发 RDMA）。
2. **Q：为什么细粒度 MoE（如 DeepSeek 256 专家）常设 `ETP=1`（专家不做 TP）？**  
   A：单专家中间维本就很窄，再切 TP 会让 Grouped GEMM 的 $N$ 维过小导致 Tensor Core 算力崩塌，且白白挤占原本可留给 EP All-to-All 的机内 NVLink 带宽。
3. **Q：什么是 Router Z-Loss？**  
   A：对门控 logits 施加轻微正则 $\mathcal{L}_z = \frac{1}{T}\sum_t (\log\sum_i e^{x_{t,i}})^2$，防止 BF16 下 logits 漂移溢出引发梯度爆炸；同时工程强制 Router 全程 **FP32**。
