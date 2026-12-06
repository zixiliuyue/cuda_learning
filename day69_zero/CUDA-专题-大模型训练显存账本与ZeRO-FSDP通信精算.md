# CUDA 专题：大模型训练显存账本与 ZeRO / FSDP 通信精算

> 本文为 [Day 69 ZeRO 显存优化](./README.md) 的核心深度专题，跳过基础概念复述，系统精算大模型混合精度训练的**静态模型状态账本（16Ψ 及生产级变体）**、**Transformer 激活值显存逐算子推导**、**DDP vs ZeRO-1/2/3 与 PyTorch FSDP 通信量精确证明**，以及 **ZeRO-Offload 的 PCIe 带宽瓶颈临界数学模型**。关联阅读：[Day 67 分布式基础](../day67_distributed_basics/README.md)｜[Day 68 DDP](../day68_ddp/README.md)｜[Day 70 张量并行](../day70_tensor_parallel/README.md)｜[Day 75 梯度检查点](../day75_gradient_checkpoint/README.md)｜[Day 77 FSDP](../day77_fsdp/README.md)。

---

## 1. 混合精度 AdamW 显存账本：16Ψ 与工业界真实 18Ψ/20Ψ 细节

设模型可训练参数总量为 $\Psi$，采用标准 **FP16/BF16 前向反向 + FP32 主权重 AdamW 优化器**（为何需要 FP32 主权重与动量见 [Day 26 混合精度](../day26_amp_training/README.md)）。每 1 个参数的静态状态占用如下：

| 状态分量 | 数据类型 | 字节 / 参数 | 占比 | 存在意义 |
|---|---|---|---|---|
| **模型参数（Model Weights）** | FP16 / BF16 | `2 B` | 12.5% | 前向与反向 GEMM 读取（Tensor Core 输入） |
| **梯度（Gradients）** | FP16 / BF16 | `2 B` | 12.5% | 反向传播产出，供 AllReduce / ReduceScatter 同步 |
| **FP32 主参数（Master Weights）** | FP32 | `4 B` | 25.0% | 防止微小更新 $\eta \cdot g$ 在 BF16/FP16 下直接舍入归零 |
| **AdamW 一阶动量 $m_t$** | FP32 | `4 B` | 25.0% | 梯度的指数移动平均 $\beta_1 m_{t-1} + (1-\beta_1) g_t$ |
| **AdamW 二阶方差 $v_t$** | FP32 | `4 B` | 25.0% | 梯度平方移动平均 $\beta_2 v_{t-1} + (1-\beta_2) g_t^2$（需宽动态范围） |
| **理论基准合计（Model States）** | — | **`16Ψ Bytes`** | **100%** | **7B 模型仅静态状态即占 $7\times 10^9 \times 16 \approx 112\text{ GB}$** |

> **⚠️ 生产级框架的隐藏 +2Ψ ~ +4Ψ 差额**：
> 1. **FP32 梯度累积缓冲区（Main Grad）**：在 Megatron-LM、DeepSpeed BF16 Optimizer 与多步梯度累积中，为了防止多 micro-batch 累加 BF16 梯度发生精度塌陷，梯度缓冲常直接以 **FP32（4Ψ）** 维护，此时静态账本上升为 **`18Ψ`**（若同时保留通信临时 FP16 梯度副本则为 `20Ψ`）。
> 2. **CUDA Caching Allocator 碎片与临时工作区**：PyTorch 显存分配器预留碎片、NCCL 通信 Bucket/Buffer 与 cuBLAS Workspace 通常还会额外吃掉 **10% ~ 15%** 的 HBM 容量，规划显存时绝不能按 80 GB 满额严丝合缝去卡。

---

## 2. 被新手忽略的显存大头：Transformer 激活值精确推导

静态模型状态（$16\Psi$）仅与参数量有关，与 Batch Size 和序列长度无关；但在长上下文（8K~128K）或大 Batch 训练中，真正撑爆显存的往往是**反向传播必须留存的前向中间激活（Activations）**！

依据 Megatron-LM 经典论文（*Reducing Activation Recomputation in Large Transformer Models*, Korthikanti et al., 2022），设：
- $s$：序列长度（Sequence Length），$b$：微批次大小（Micro-Batch Size）
- $h$：隐藏维度（Hidden Size），$a$：注意力头数（Attention Heads），$L$：Transformer 层数

以标准 **FP16/BF16（每元素 2 Bytes，Dropout Mask 为 1 Byte）** 逐算子清点**单层 Transformer Block** 必须保存的激活显存：

### 2.1 Attention 子块激活拆解
1. **Pre-Attention LayerNorm/RMSNorm 输入**：$2 s b h$ 字节（用于 Norm 反向）。
2. **QKV 线性投影共享输入**：$2 s b h$ 字节（算 $dW_Q, dW_K, dW_V$）。
3. **注意力分数计算 $QK^T$ 所需的 $Q, K$**：$2 \times 2 s b h = 4 s b h$ 字节。
4. **Softmax 输入（Attention Scores $[b, a, s, s]$）**：$2 a s^2 b$ 字节（反向求 Softmax 梯度）。
5. **Attention Dropout 输出与 1-byte Mask**：$2 a s^2 b + 1 a s^2 b = 3 a s^2 b$ 字节。
6. **Attention Output × $V$ 所需的 $V$ 与输出投影 $W_O$ 输入**：$2 s b h + 2 s b h = 4 s b h$ 字节。
7. **Post-Attention Dropout Mask**：$1 s b h$ 字节。
- **Attention 小计**：$11 s b h + 5 a s^2 b$ 字节（若不含 Norm 计入 MLP 侧则为 $10 s b h + 5 a s^2 b$，总和一致）。

### 2.2 MLP 子块激活拆解（标准 4h GeLU 架构）
1. **Pre-MLP LayerNorm 输入**：$2 s b h$ 字节。
2. **第一个 Linear（$h \to 4h$）输入**：$2 s b h$ 字节。
3. **GeLU 激活函数输入（形状 $[b, s, 4h]$）**：$2 \times 4 s b h = 8 s b h$ 字节。
4. **第二个 Linear（$4h \to h$）输入（形状 $[b, s, 4h]$）**：$8 s b h$ 字节。
5. **Post-MLP Dropout Mask**：$1 s b h$ 字节。
- **MLP 小计**：$21 s b h$ 字节（*注：现代 LLaMA 采用 SwiGLU，中间维约 $\frac{8}{3}h$ 且多一个 Gate 分支，系数与 $21sbh$ 量级相近*）。

### 2.3 整网激活显存总公式与三大压榨手段

将上述所有项相加（含两侧 Norm 与 Dropout Mask），得到全网 $L$ 层的经典精算公式：

$$M_{\text{act}} = s b h L \left(34 + \frac{5 a s}{h}\right) \text{ Bytes}$$

**直观数值震撼（以 7B 模型 $L=32, h=4096, a=32, b=1$ 为例）**：
- 短序列 $s = 2048$：$34 + \frac{5 \times 32 \times 2048}{4096} = 34 + 80 = 114$ $\implies M_{\text{act}} \approx \mathbf{30.6\text{ GB}}$（已超模型 FP16 权重两倍！）。
- 长序列 $s = 16384$：$34 + 640 = 674$ $\implies M_{\text{act}} \approx \mathbf{1,447\text{ GB}}$（二次项 $5 a s^2 b$ 瞬间引爆显存！）。

**工业界三板斧精准拆弹**：
1. **FlashAttention（见 [Day 31](../day31_flash_attention/README.md)）**：彻底不落盘 $O(s^2)$ 的 Attention 矩阵与 Dropout Mask，直接将公式里的 **$5 a s / h$ 这一整项归零**！$M_{\text{act}}$ 骤降为线性 $O(s)$ 级别。
2. **Gradient Checkpointing（见 [Day 75](../day75_gradient_checkpoint/README.md)）**：每层仅保留 1 份输入激活（$2 s b h L$ Bytes），反向时重算该层前向，以 **+33% 计算量**换取激活显存直降 **15x~20x**。
3. **Sequence Parallelism（见 [Day 72](../day72_sequence_parallel/README.md)）**：配合张量并行将剩余的 LayerNorm/Dropout 激活沿序列维切分到 $N_{\text{TP}}$ 张卡上。

---

## 3. DDP vs ZeRO-1/2/3 / FSDP：显存与通信量严格精算

很多工程师以为「ZeRO-1/2 省了显存，通信量一定会变大」，或者记不清 ZeRO-3 为什么通信量是 **1.5 倍**。下面通过集合通信原语的精确字节流彻底算清这笔账。

### 3.1 集合通信基准成本（Ring 拓扑，$N$ 张卡，张量规模 $\Phi$ 元素）

在 Ring 拓扑下，每张卡实际发出和接收的数据量严格为（推导见 [Day 67](../day67_distributed_basics/README.md) 与 [Day 81](../day81_nccl_algorithms/README.md)）：
- **`ReduceScatter`**：每卡发送 $\frac{N-1}{N}\Phi \approx \mathbf{1\cdot\Phi}$
- **`AllGather`**：每卡发送 $\frac{N-1}{N}\Phi \approx \mathbf{1\cdot\Phi}$
- **`AllReduce`**（等价 `ReduceScatter + AllGather`）：每卡发送 $2\frac{N-1}{N}\Phi \approx \mathbf{2\cdot\Phi}$

### 3.2 四大方案逐阶段执行流与通信量证明（以参数量 $\Psi$ 计）

```
【DDP】
  Fwd (本地完整 P) ──► Bwd (算完整 G) ──► AllReduce(G) [2Ψ] ──► 本地更新全部 O & P
  总通信量 = 2Ψ (即 FP16 下 4Ψ Bytes)

【ZeRO-1 (切分优化器状态 O)】
  Fwd (完整 P) ──► Bwd (完整 G) ──► ReduceScatter(G) [1Ψ] (每卡只留 1/N 梯度)
  ──► 每卡仅更新自己的 1/N 优化器状态 O 与 1/N 参数 ──► AllGather(P) [1Ψ] (拼回完整 P)
  总通信量 = 1Ψ + 1Ψ = 2Ψ   ★ 与 DDP 完全相等！白嫖 75% 静态显存切分！

【ZeRO-2 (切分优化器状态 O + 梯度 G)】
  Fwd (完整 P) ──► Bwd 逐层算出某层 G_l 立刻 ReduceScatter(G_l) [累计 1Ψ] 并马上释放非本卡分片！
  ──► 每卡更新 1/N 的 O & P ──► AllGather(P) [1Ψ]
  总通信量 = 1Ψ + 1Ψ = 2Ψ   ★ 通信量仍与 DDP 完全相等！进一步消除未归属梯度峰值！

【ZeRO-3 / FSDP FULL_SHARD (全切分 P + G + O)】
  Fwd 逐层：AllGather(P_l) [累计 1Ψ] ──► 算前向 ──► 立刻释放非本卡参数分片！
  Bwd 逐层：AllGather(P_l) [累计 1Ψ] ──► 算反向 ──► 释放 P_l ──► ReduceScatter(G_l) [累计 1Ψ]
  Step：    每卡本地更新 1/N 的 O & P（无需再 AllGather 参数！）
  总通信量 = 1Ψ (Fwd AG) + 1Ψ (Bwd AG) + 1Ψ (Bwd RS) = 3Ψ  ★ 恰好是 DDP 的 1.5 倍！
```

### 3.3 显存与通信全景对照表（FP16/BF16 计算，$N$ 卡数据并行）

| 策略 | PyTorch FSDP 对应策略 | 单卡静态显存 | 每步通信量（元素数） | FP16 通信字节/卡 | 相对 DDP 通信倍率 |
|---|---|---|---|---|---|
| **DDP** | `NO_SHARD` | $16\Psi$ | $2\Psi$ | $4\Psi\text{ B}$ | `1.0x` |
| **ZeRO-1** | — | $4\Psi + \frac{12\Psi}{N}$ | $2\Psi$ | $4\Psi\text{ B}$ | **`1.0x`** |
| **ZeRO-2** | `SHARD_GRAD_OP` | $2\Psi + \frac{14\Psi}{N}$ | $2\Psi$ | $4\Psi\text{ B}$ | **`1.0x`** |
| **ZeRO-3** | `FULL_SHARD` | $\frac{16\Psi}{N}$ | $3\Psi$ | $6\Psi\text{ B}$ | **`1.5x`** |
| **ZeRO-3 (保留 Fwd 参数)** | `reshard_after_forward=False` | $2\Psi + \frac{14\Psi}{N}$ (峰值) | $2\Psi$ | $4\Psi\text{ B}$ | **`1.0x`**（显存充裕时省去反向 AG） |

### 3.4 真实规模数值核算（Llama-7B / 70B 静态模型状态，单卡 GB）

| 模型规模 × 卡数 | DDP | ZeRO-1 | ZeRO-2 | ZeRO-3 / FSDP | 能否塞进单卡 80GB H100？ |
|---|---|---|---|---|---|
| **7B × 8 卡** | 112.0 GB (OOM) | 38.5 GB | 26.25 GB | **14.0 GB** | ZeRO-1/2/3 均可，推荐 **ZeRO-2**（零额外通信） |
| **70B × 8 卡** | 1,120 GB (OOM) | 385 GB (OOM) | 262.5 GB (OOM) | 140 GB (OOM) | 8 卡放不下，需 16~32 卡 ZeRO-3 或加 TP/Offload |
| **70B × 64 卡** | 1,120 GB (OOM) | 293 GB (OOM) | 155 GB (OOM) | **17.5 GB** | ZeRO-3 极度宽裕，留足 60GB+ 给激活与长序列 |

### 3.5 PyTorch FSDP 工程演进：Hybrid Shard 与 FSDP2

在多机 64~512 卡集群中，跨机 InfiniBand 带宽（~50~400 GB/s）远低于机内 NVLink（900 GB/s）。如果把 ZeRO-3 的逐层 `AllGather` 铺满 64 台机器，机间通信延迟会把训练拖垮。
- **`HYBRID_SHARD`（HSDP / ZeRO++ 思想）**：**机内 8 卡走 ZeRO-3（吃满 NVLink 高带宽切分参数），机间走 DDP AllReduce（仅在反向末尾同步一次梯度，通信量从 $3\Psi$ 降回 $2\Psi$ 跨机且可大块重叠）**，是千卡集群训练 7B~70B 的绝对黄金拓扑！
- **FSDP2（`fully_shard`, Per-Parameter DTensor）**：彻底抛弃 FSDP1 复杂脆弱的 `FlatParameter`（把多层拼成一根巨型一维张量导致与 `torch.compile`、LoRA 冻结参数、混合精度冲突），改为基于 **`DTensor` 对每个参数张量沿 dim-0 独立切分**，内存视图干净、通信预取更易被编译器融合，且无缝支持 `float8` 行级缩放。

---

## 4. ZeRO-Offload / ZeRO-Infinity 的 PCIe 带宽瓶颈精算

当 GPU 总显存实在装不下模型状态（例如单卡 RTX 4090 / 8×A100 强训超大模型）时，ZeRO-Offload 将 **FP32 主权重 + AdamW 动量 $m, v$（$12\Psi$）** 甚至参数卸载至 Host CPU DRAM（乃至 NVMe SSD），每步在 GPU 上算完前向/反向，把 FP16 梯度通过 PCIe 传给 CPU 执行 AVX-512 SIMD AdamW，再把更新后的 FP16 参数传回 GPU。

### 4.1 PCIe vs HBM 的悬殊物理代差

| 互连通道 | 理论单向峰值 | 实际有效持续带宽（Pinned Memory） | 与 H100 HBM3 (3350 GB/s) 的差距 |
|---|---|---|---|
| **PCIe Gen4 ×16**（A100 / 4090） | 31.5 GB/s | **~24 ~ 26 GB/s** | 慢 **~130 倍** |
| **PCIe Gen5 ×16**（H100 PCIe/SXM Host） | 63.0 GB/s | **~48 ~ 52 GB/s** | 慢 **~65 倍** |
| **GH200 NVLink-C2C** | 450 GB/s | ~380 GB/s | 仅慢 ~9 倍（质变！） |

### 4.2 临界 Batch Size 推导：什么时候 Offload 不会被 PCIe 卡死？

对于参数量 $\Psi$、每步处理总 Token 数 $T_{\text{step}}$ 的 Transformer 训练：
- **GPU 前向 + 反向总计算量**：$F_{\text{compute}} \approx 6 \Psi T_{\text{step}}\text{ FLOPs}$（不含重计算；开重计算为 $8\Psi T_{\text{step}}$）。
- **PCIe 每步往返总数据量**：上传 FP16 梯度 $2\Psi$ 字节 + 下发更新后 FP16 参数 $2\Psi$ 字节 $= \mathbf{4\Psi\text{ Bytes}}$（注：双向全双工下可部分重叠，串行最坏按 $4\Psi$、理想全双工按 $2\Psi$ 算）。

要让 PCIe 传输被 GPU 计算完全掩盖，必须满足 $t_{\text{compute}} \ge t_{\text{PCIe}}$：

$$\frac{6 \Psi T_{\text{step}}}{\text{FLOPS}_{\text{GPU}}} \ge \frac{4 \Psi}{\text{BW}_{\text{PCIe}}} \quad \Longrightarrow \quad T_{\text{crit}} \ge \frac{2}{3} \cdot \frac{\text{FLOPS}_{\text{GPU}}}{\text{BW}_{\text{PCIe}}}$$

**代入真实硬件参数震撼一算**（神奇的是，**$\Psi$ 在不等式两边直接约掉了！临界 Token 数只取决于硬件算力与 PCIe 带宽之比**）：
- **A100-80G**（有效 FP16 算力 $\approx 150\text{ TFLOPS}$，PCIe Gen4 有效 $25\text{ GB/s}$）：
  $$T_{\text{crit}} \ge \frac{2}{3} \times \frac{1.5 \times 10^{14}}{2.5 \times 10^{10}} = \mathbf{4,000\text{ Tokens / GPU / Step}}$$
- **H100-80G**（有效 BF16 算力 $\approx 450\text{ TFLOPS}$，PCIe Gen5 有效 $50\text{ GB/s}$）：
  $$T_{\text{crit}} \ge \frac{2}{3} \times \frac{4.5 \times 10^{14}}{5.0 \times 10^{10}} = \mathbf{6,000\text{ Tokens / GPU / Step}}$$
- 此外还需考虑 **CPU AdamW 执行时间**：单核更新 $12\Psi$ 状态受限于主机 DDR4/DDR5 带宽（~100~300 GB/s），8 张 GPU 共享同一个 CPU Socket 时带宽会被 8 等分，往往需要把 **Gradient Accumulation 步数放大**，每 $K$ 个 micro-step 才做一次 CPU Offload 同步与更新，将 PCIe 与 CPU 耗时平摊到 $1/K$！

---

## 5. 面试高频深挖 Q&A

1. **Q：为什么 ZeRO-1 和 ZeRO-2 的总通信量与 DDP 完全一样（都是 $2\Psi$），既然没多花通信，为什么不永远默认开 ZeRO-2 而还要用 DDP？**
   - **答**：理论总字节数相同，但**通信重叠（Overlap）与小包调度效率不同**。DDP 在反向传播中直接把相邻梯度打包做融合 `AllReduce`，所有卡参数全量就绪、优化器一步到位；而 ZeRO-1/2 在反向做 `ReduceScatter`，在 `optimizer.step()` 结束后还要多插一轮 `AllGather` 参数，这一轮 `AllGather` 位于 `step()` 与下一轮 `forward()` 之间，如果未做精细的异步预取（Prefetch），更容易暴露出同步气泡；在小模型能轻松装进单卡时，DDP 的框架开销更轻、实测吞吐略高。
2. **Q：ZeRO-3 / FSDP 开启 `overlap_comm` 时，如何防止预取（Prefetch）把省下来的显存又吃爆了？**
   - **答**：如果 CPU 发射端跑得比 GPU 计算快，异步预取会把后面 5~10 层的 `AllGather` 参数一次性提前拉进 HBM，瞬间触发 OOM！PyTorch FSDP 专门引入了 **`limit_all_gathers=True`**（通过 CUDA Event 强制限制同时在途的 AllGather 数量不超过 1~2 个），用极微小的 CPU 同步换取严格的峰值显存封顶。
3. **Q：既然 ZeRO-3 能把参数显存除以 $N$，那为什么训 70B/405B 模型不能只用纯 ZeRO-3，还得叠加 Tensor Parallelism（TP）与 Pipeline Parallelism（PP）？**
   - **答**：原因有三：① **激活显存不随 ZeRO-3 切分**，单卡必须跑完整一层的矩阵乘，超长上下文时单卡激活仍会 OOM，必须靠 TP+SP 切激活；② **Global Batch Size 上限约束**，纯数据并行扩到 1024 卡时，即便每卡 `micro_batch=1`，总 Batch 也高达 1024 序列，容易超过收敛临界批量（Critical Batch Size）导致统计效率下降，必须用 TP/PP 在不放大 Batch 的前提下吃进更多算力；③ **通信域局部化**，将高频细粒度通信（TP）锁在机内 NVLink，将低频点对点通信（PP）放到机间，整体 MFU 远高于千卡扁平 ZeRO-3。
