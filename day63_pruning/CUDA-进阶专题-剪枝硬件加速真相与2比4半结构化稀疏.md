# CUDA 进阶专题：剪枝硬件加速真相与 2:4 半结构化稀疏

> 本文为 [Day 63 剪枝](./README.md) 的 GPU 体系结构与稀疏计算深挖专题，跳过基础幅值/通道剪枝流程，重点揭示**为何 70% 非结构化剪枝在 GPU 上反而更慢**、**LLM 结构化剪枝的硬件对齐约束**、**NVIDIA 2:4 半结构化稀疏 Tensor Core 底层架构**，以及 **SparseGPT / Wanda 一步式大模型剪枝算法**。关联阅读：[Day 32 cuSPARSE](../day32_cusparse/README.md)｜[Day 62 大模型量化](../day62_llm_quant/README.md)｜[Day 64 知识蒸馏](../day64_distillation/README.md)。

---

## 1. 残酷真相：为什么 70% 非结构化剪枝在 GPU 上反而更慢？

论文里常见「非结构化剪枝 70%~80% 权重而精度几乎无损」，但一旦部署到 NVIDIA GPU 上，吞吐往往比稠密（Dense）矩阵**慢 1.5x ~ 4x**。根源在于现代 GPU 的 SIMT 与 Tensor Core 架构极度依赖规则访存与静态调度：

| 硬件瓶颈维度 | 稠密 GEMM（cuBLAS） | 70% 非结构化稀疏（CSR / COO SpMM） |
|---|---|---|
| **算力单元** | **Tensor Core**（H100 FP16 989 TFLOPS） | 退化为 **SIMT CUDA Core**（仅 ~67 TFLOPS，差 **15x**！） |
| **全局访存合并** | 128B Cache Line 连续合并访问 | 间接索引 `x[col_idx[i]]` 随机跳跃，带宽利用率跌破 20% |
| **元数据开销** | 0 额外存储 | CSR 需存 `col_idx`（INT32，4B）+ `row_ptr`，FP16 权重每个非零元需 **6B**（是原 2B 的 3 倍！70% 稀疏仅省 $1 - 0.3\times 3 = 10\%$ 显存） |
| **Warp 负载均衡** | 每线程块固定 Tile 大小，无分支 | 各行非零元数量高度不均，同 Warp 内长行拖死短行（Tail Effect） |

**量化盈亏平衡点**：在 NVIDIA GPU 上，通用 CSR SpMM 要追平稠密 cuBLAS Tensor Core，非结构化稀疏度通常必须达到 **> 95% ~ 98%**（此时精度早已崩盘）。因此，「非结构化稀疏 = 论文友好、GPU 灾难」是系统工程的铁律。

---

## 2. 现代 LLM 的结构化剪枝与硬件对齐约束

结构化剪枝直接删除完整维度，产出一个**更小的稠密矩阵**，无需任何特殊稀疏 Kernel。在大模型（如 NVIDIA Nemotron / Minitron、ShortGPT）中，主流结构化维度有三种：

1. **宽度剪枝（Width Pruning）**：裁剪 FFN 中间维度 $d_{\text{ff}}$ 或隐藏维度 $d_{\text{model}}$（按激活感知的通道重要性评分）。
2. **注意力头剪枝（Head / GQA Pruning）**：删除冗余 Query/KV 头，或将 MHA 剪枝重构为 GQA，直接削减 Decode 阶段的 KV Cache 占用。
3. **深度剪枝（Depth / Layer Dropping）**：基于块影响力（Block Influence, $1 - \cos(X_l, X_{l+1})$）直接移除整层 Transformer Block——因为跳过整层可**线性减少串行 Kernel Launch 延迟与通信同步点**，对低延迟 Decode 收益往往高于同压缩率的宽度剪枝。

> **⚠️ CUDA 硬件对齐红线**：结构化剪枝后的通道数/头数维度**严禁剪成质数或奇数**（例如把 4096 剪成 3117）！Tensor Core Tile（`m16n8k16` / `m64nNk16`）与 128-bit 向量化加载（`LDG.128`）要求矩阵维度必须是 **8、16 甚至 64 的整数倍**；不对齐会导致 cuBLAS 触发慢速 Pad/Unaligned Kernel，吞吐直接掉队 20%~35%。

---

## 3. NVIDIA 2:4 半结构化稀疏（Semi-Structured Sparsity）硬件剖析

为了兼顾「非结构化的高精度」与「结构化的高硬件效率」，NVIDIA 从 Ampere（A100/RTX 30）起在 Tensor Core 内部硬化了 **2:4 稀疏指令（`mma.sp`）**：强制每连续 4 个权重元素中**至少有 2 个为 0**（严格 50% 稀疏度）。

### 3.1 硬件压缩格式与 2x 算力执行流

```
原始稠密权重（沿归约维 K，每 4 个为一组）：
  [ w0,  0,  w2,  0 ]   [ 0,  w5,  w6,  0 ]   [ w8,  0,  0, w11 ]

                ▼  离线压缩 (cusparseLtSpMMACompress)

压缩非零值矩阵（体积严格减半 50%）：
  [ w0, w2 ]            [ w5, w6 ]            [ w8, w11 ]

2-bit 索引元数据（Metadata，每非零元仅 2 bits = 12.5% 额外存储）：
  [ 00, 10 ]            [ 01, 10 ]            [ 00, 11 ]
       │
       ▼  硬件运行期：Sparse Tensor Core 内部多路选择器（MUX）
  直接根据 2-bit 索引，从稠密激活矩阵中精确选出对应位置的 2 个激活值参与乘加！
  效果：单周期跳过 50% 零乘加 ──► 理论计算吞吐翻倍（2.0x Dense Tensor Core）！
```

### 3.2 2:4 稀疏的真实性能边界（Compute-bound vs Memory-bound）

| 运行工况 | 实测端到端加速比 | 硬件机理 |
|---|---|---|
| **Compute-bound GEMM**（大 Batch / LLM Prefill / ViT） | **1.4x ~ 1.75x**（接近 2x 理论上限） | `mma.sp` 指令周期减半，元数据读取开销被计算掩盖 |
| **Memory-bound GEMV**（LLM Batch=1 Decode） | **1.3x ~ 1.55x**（远低于 2x） | 权重+元数据总访存为 $50\% + 12.5\% = 62.5\%$（约省 37.5% HBM 流量），受限于内存带宽而非算力 |
| **2:4 稀疏 + INT8/FP8/INT4 叠加** | **可达 2.5x ~ 3.5x 综合提速** | 硬件支持 `FP16 / BF16 / TF32 / FP8 / INT8` 2:4 `mma.sp`（如 Marlin-2:4 可叠 W4A16 + 2:4） |

**PyTorch 2.x 调用 2:4 稀疏（基于 cuSPARSELt / CUTLASS）骨架**：
```python
import torch
from torch.sparse import to_sparse_semi_structured

# 1. 对权重沿输入通道 K 维强制施加 2:4 掩码（如 Wanda/SparseGPT 产出）
w_pruned = apply_2_4_mask(linear.weight.half().cuda())  # shape 需为 64 倍数
# 2. 离线压缩为硬件 2:4 布局（非零值 + 2-bit metadata）
linear.weight = torch.nn.Parameter(to_sparse_semi_structured(w_pruned))
# 3. 前向自动路由至 cuSPARSELt / CUTLASS Sparse Tensor Core Kernel
y = linear(x_fp16)
```

---

## 4. 大模型一步式 2:4 剪枝：SparseGPT vs Wanda

传统 `train → prune → fine-tune` 在 70B LLM 上微调代价高昂。现代一步式（One-Shot）剪枝可在单卡数分钟内完成 2:4 稀疏化，且几乎无需重训：

| 算法 | 核心重要性准则 | 是否做权重更新补偿？ | 特点与工程权衡 |
|---|---|---|---|
| **Magnitude** | $S_{ij} = |W_{ij}|$ | 否 | LLM 上表现灾难（易剪掉小权重但对应巨大离群激活的连接！） |
| **SparseGPT**（ICML 2023） | $S_{ij} = \frac{W_{ij}^2}{[H^{-1}]_{jj}}$（OBS 二阶准则） | **是**（与 GPTQ 同源的逐列 Hessian 逆误差补偿） | 精度极高，支持 2:4 + 量化联合压缩，但需计算 $H^{-1}$，耗时长 |
| **Wanda**（ICLR 2024） | **$S_{ij} = |W_{ij}| \cdot \|X_j\|_2$**（权重幅值 × 输入激活 L2 范数） | **否**（零权重更新！） | **无矩阵求逆**，70B 仅需数分钟，直接按每行每 4 个元素取 Top-2，精度逼近 SparseGPT 且无过拟合风险 |

**Wanda 为何如此简单却有效？** 因为它直击了 [Day 62 专题](../day62_llm_quant/CUDA-专题-大模型低比特量化底层剖析与演进.md)揭示的 LLM 激活离群通道本质——一个绝对值很小的权重 $W_{ij}$，如果乘在一个幅值高达 80 的离群激活通道 $\|X_j\|_2$ 上，其真实输出贡献巨大，绝不能按纯幅值剪掉！

---

## 5. 面试高频深挖 Q&A

1. **Q：既然 2:4 稀疏在 Ampere/Hopper 上理论有 2x 算力，为什么工业界 LLM 部署中 W4A16/FP8 量化远比 2:4 稀疏普及？**
   - **答**：原因有三：① 2:4 稀疏（保留 50% FP16 + 12.5% 元数据）仅压缩约 **37.5% 显存**，远不如 W4A16（压缩 **75% 显存**）对 Decode 带宽瓶颈的收益大；② 50% 强制每 4 删 2 的精度损失普遍高于 FP8 量化（FP8 几乎无损且同样提供 2x Tensor Core 算力）；③ 仅当需要压榨极致吞吐（如 FP8 + 2:4 组合，或固定显存预算下追求极高 Prefill QPS）且允许短周期恢复微调（LoRA/蒸馏）时，2:4 才最具性价比。
2. **Q：2:4 稀疏的 2-bit 元数据为什么只占 12.5% 而不是 25%？**
   - **答**：压缩只对**保留的 2 个非零元素**各存一个 2-bit 索引（共 4 bits），相对于原来 4 个 FP16 元素（$4 \times 16 = 64\text{ bits}$），元数据占比为 $4 / 64 = \mathbf{6.25\%}$；相对于原 4 个 INT8/FP8 元素（$4 \times 8 = 32\text{ bits}$），元数据占比才为 $4 / 32 = \mathbf{12.5\%}$。
3. **Q：为什么结构化剪枝掉点后，用「知识蒸馏」做恢复微调比用普通 Cross-Entropy 效果好得多？**
   - **答**：剪枝后的子网容量骤降，硬标签信息太稀疏；利用未剪枝的原大模型做 Teacher 提供 Logits 软分布蒸馏（如 NVIDIA Minitron 范式，见 [Day 64 专题](../day64_distillation/CUDA-进阶专题-知识蒸馏损失函数与LLM在线蒸馏实践.md)），只需极少 Token（原始预训练数据的 1%~3%）就能高效找回 95% 以上的能力。
