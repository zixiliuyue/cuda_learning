# CUDA 进阶专题：计算通信重叠极限艺术与 SM 抢占治理

> 导航：[本天实验](./README.md) · [Day 70 TP](../day70_tensor_parallel/CUDA-进阶专题-Megatron张量并行数学等价与通信消除.md) · [Day 77 FSDP2](../day77_fsdp/CUDA-进阶专题-FSDP到FSDP2-DTensor架构演进剖析.md) · [Day 81 NCCL 底层](../day81_nccl_algorithms/CUDA-专题-NCCL集合通信算法底层与AlphaBeta推导.md)

---

## 一、FSDP / ZeRO 异步预取双缓冲流水

在 FSDP2 / ZeRO-3 中，利用双流（Compute Stream + Comm Stream）与 `cudaStreamWaitEvent` 构建两级流水线，用第 $l$ 层计算掩盖第 $l+1$ 层权重 `AllGather` 及上一层梯度 `ReduceScatter`：

```text
Comm Stream:    [AG L0] [AG L1]────▶ [AG L2]────▶ ... ──▶ [RS grad L2] [RS grad L1]
                   │       │            │                      ▲            ▲
             Event ▼       ▼            ▼                      │            │
Compute Stream:    └──[Fwd L0]──▶ [Fwd L1]──▶ [Fwd L2] ──▶ [Bwd L2] ──▶ [Bwd L1]
```

**代价与约束**：需为 Unsharded 权重保留 **2 层双缓冲（Double Buffering）** 瞬时显存，且用显式 Event 同步防竞态覆写（彻底取代 FSDP1 易致碎片的 `record_stream`）。

---

## 二、TP GEMM-通信细粒度切块重叠与 Bulk Overlap

Megatron TP+SP 中，`AllGather → ColLinear` 与 `RowLinear → ReduceScatter` 处于强依赖关键路径。破局核心是**沿 Token 维 $M = b s$ 将大 GEMM 拆成 $K$ 个微块**（TransformerEngine **Userbuffers** / **NVSHMEM** / **Flux**）：

```text
【AG + ColParallel GEMM 切块重叠】（预分配 NVLink IPC Userbuffer）
  Step 0:   Comm: P2P DMA 搬入 Chunk 1   ||   Compute: cuBLASLt GEMM(Chunk 0, W_col)
  Step 1:   Comm: P2P DMA 搬入 Chunk 2   ||   Compute: cuBLASLt GEMM(Chunk 1, W_col)
  ...
  Step K-1: (通信已提前收尾!)             ||   Compute: cuBLASLt GEMM(Chunk K-1, W_col)
```

同理，`RowParallel GEMM + RS` 每算完一块 $[M/K, h]$ 即借原子信号量送入 `ReduceScatter` 环。
- **零切碎红利——Bulk Overlap**：在 ColumnParallel 反向传播中，先算输入梯度 $\nabla_X = \nabla_Y W^\top$ 并立刻触发其 **`ReduceScatter`**；与此同时，Compute Stream 完整不切块地计算权重梯度 **$\nabla_W = X^\top \nabla_Y$**。既无 GEMM 切碎折损，又吃掉近 100% 反向 TP 通信！

---

## 三、隐蔽杀手：SM 抢占陷阱与 Wave Quantization

工程师常遇到“Trace 里 Compute 与 NCCL 完美重叠，但 Step Time 反慢 10%”的怪象，真凶是 **SM Contention（SM 抢占）**：
1. **NCCL 不是免费 DMA**：NCCL Ring/Tree 以持久 CUDA Kernel 运行，默认可抢走 **16–32 个 SM**（每 Channel 占 1–2 CTA）；
2. **Wave Quantization 尾波灾难**：在 H100（132 SM）上，原本 1 Wave 跑完的 132 个 GEMM Block，被 NCCL 抢走 16 SM 后被迫裂成 **第 1 Wave（116 块）+ 第 2 尾波（16 块，100 个 SM 空转！）**，GEMM 耗时暴涨 **+50%–80%**；
3. **反向饥饿（Head-of-Line Blocking）**：GPU Thread Block 不可抢占，若大 GEMM 先铺满全卡，即使 NCCL 在高优先级 Stream 也会被迫干等无法启动。

| 治理手段 | 底层机制 | 优缺点与定位 |
| :--- | :--- | :--- |
| **`NCCL_MAX_NCHANNELS=4/8`** | 强限 NCCL 最多只占 4–8 个 SM | 零代码改动；但无法阻止大 GEMM 反向饿死 NCCL |
| **CUDA Green Contexts**（Hopper / 12.4+） | **硬件静态 SM 分区**（如 `124 SM` 算 + `8 SM` 专供 NCCL） | **彻底根治双向抢占与尾波！** GEMM 自动按 124 SM 对齐 |
| **Copy Engine (CE) DMA** | Userbuffers / P2P 走 `cudaMemcpyPeerAsync` 硬件引擎，**0 SM 占用** | 适合 `AllGather`/P2P；规约操作配 **NVLS 交换机硬件 ALU** |

```bash
# 生产环境 SM 抢占与通信优先级调优速查
export NCCL_MAX_NCHANNELS=8           # 限制 NCCL 通道数，防 H100 132 SM 触发 GEMM Wave 尾波
export CUDA_DEVICE_MAX_CONNECTIONS=1  # 强制按 Host 下发顺序仲裁，保 TP 通信流优先拿 SM
# TransformerEngine 开启 TP Userbuffers 切块重叠：
# --tp-comm-overlap --tp-comm-bulk-wgrad --tp-comm-bulk-dgrad
```

```cpp
// CUDA 12.4+ Green Contexts 硬件级 SM 分区核心思路（消除 Compute 与 NCCL 互相抢占）
// 1. cuDeviceGetDevResource(..., CU_DEV_RESOURCE_TYPE_SM) 获取全卡 132 SM 资源池
// 2. cuDevSmResourceSplitByCount 拆为 compute_res (124 SM) 与 comm_res (8 SM)
// 3. 分别绑定到 cuGreenCtxCreate → Compute Stream 与 NCCL Comm Stream 完全硬件隔离！
```

---

## 四、高频面试追问（Interview Follow-ups）

1. **Q：为什么 Megatron 经典脚本强制设 `CUDA_DEVICE_MAX_CONNECTIONS=1`？**  
   A：默认 8 条硬件队列会使后下发的小计算核与先下发的通信核并行乱序竞争 SM，拖慢关键路径通信启动；设为 1 强制按 Host 提交序仲裁，确保提前发起的通信优先拿到 SM（启用 Green Contexts 后可解除该限制）。
2. **Q：TP 切块重叠的块数 $K$ 是越大越好吗？**  
   A：不是！$K$ 过大会让单块 $M/K < 128$ 导致 Tensor Core 算术强度崩塌，且累加 $K$ 倍通信启动延迟 $\alpha$；工业界 TP=8 通常仅切 $K=4$ 或 $8$。
3. **Q：Nsight Systems 里怎么一眼识别“假重叠 / SM 抢占”？**  
   A：对比开关重叠前后**同一个 GEMM Kernel 的执行时长**：若重叠态下该 GEMM 莫名拉长 30%+ 且 SM Active 满载，即为典型 SM 抢占/尾波效应。
