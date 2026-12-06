# CUDA 进阶专题：选择性激活重计算与显存算力帕累托前沿

> 导航：[本天实验](./README.md) · [Day 70 TP](../day70_tensor_parallel/CUDA-进阶专题-Megatron张量并行数学等价与通信消除.md) · [Day 72 SP/CP](../day72_sequence_parallel/CUDA-进阶专题-序列并行与长上下文ContextParallel辨析.md) · [Day 74 3D/4D 混合并行](../day74_3d_parallel/CUDA-专题-3D与4D混合并行硬件拓扑映射法则.md)

---

## 一、Transformer 单层激活显存精确拆解

在 BF16 训练中，设微批 $b$、序列长 $s$、隐藏维 $h$、头数 $a$、TP 度 $T$。Megatron v3（Korthikanti et al., 2022）给出标准 Transformer 单层激活字节数精算公式：

| 模块与保存张量 | 单层字节数（无 TP） | 开启 TP+SP 后每卡 |
| :--- | :---: | :---: |
| **Attention Linear**（QKV 输入、$Q/K/V$、$O$、Res Dropout） | $11 b s h$ | $11 b s h / T$ |
| **Core Attention**（Softmax 矩阵 $P$、Attn Dropout Mask、$P'$） | **$5 a b s^2$** | **$5 a b s^2 / T$** |
| **MLP (4h)**（2×LN 输入、Up/Down 输入、GeLU 输入、Res Dropout） | $23 b s h$ | $23 b s h / T$ |
| **单层总计** | **$s b h \left(34 + \dfrac{5 a s}{h}\right)$** | **$\dfrac{s b h}{T}\left(34 + \dfrac{5 a s}{h}\right)$** |

**震撼洞察**：$\frac{5 a s}{h}$ 项随序列长度 $s$ 平方增长！对 GPT-3 175B（$h=12288, a=96, s=2048$），$\frac{5 a s}{h}=80$，远超线性层总和 34——**超过 70% 的激活显存被 Core Attention（$QK^\top$/Softmax/Dropout）吞噬**！

---

## 二、全量 vs 选择性重计算：显存-算力帕累托前沿

- **全量重计算（Full Recompute）**：每层只存入口 $X$（$2bsh$），反向重跑所有巨型 QKV / $W_O$ / MLP GEMM。代价惨重：① 总计算从 3× 前向涨至 4× 前向（**FLOPs +33.3%**）；② 额外触发 2 次前向 TP AllGather/ReduceScatter（**TP 通信量 +50%**！）。
- **选择性重计算（Selective Recomputation）**：按 Roofline 显存/算力收益比精准开刀：

| 算子类型 | 激活显存占比 | FLOPs 占比 | 瓶颈特征 | 重算收益比 |
| :--- | :---: | :---: | :---: | :---: |
| **大型 Linear GEMM** | 低（仅输入） | **~90%–96%** | Compute-Bound | **极差（严禁重算）** |
| **Core Attention**（$QK^\top$/Softmax/Dropout） | **极高（~70%）** | **~2%–4%** | Memory-Bound | **极高（首选！）** |
| **廉价非线性和 Norm**（SwiGLU / RMSNorm） | **高（~16 $bsh$）** | **< 0.5%** | Memory-Bound | **极高（近乎免费！）** |

```text
显存节省率
 100% ┤                                ● Full Recompute (+33% FLOPs, +50% TP Comm)
  70% ┤       ★ Selective Recompute (仅重算 Memory-Bound 算子: 省 ~70% 显存, 仅 +2~4% FLOPs!)
      │     ╱  ← 帕累托最优拐点（且零额外 TP 通信！）
   0% ┼────┴───────────┴───────────────┴──────────────▶ 额外 FLOPs (%)
      0%              4%              15%            33%
```

---

## 三、FlashAttention 时代的新菜单与 Host RAM 卸载

现代训练中，**FlashAttention-2/3 已经在片上 SRAM 原生重算了 $O(s^2)$ 注意力矩阵**，免费消灭了 $\frac{5as}{h}$ 项！残余的 $34\sim 44\, b s h$ 激活可通过 Megatron-Core 细粒度选择性重计算继续压榨：
- `recompute_modules = ["layernorm", "mlp_act", "moe_act"]`：仅重算 `RMSNorm` 与 `SwiGLU`（MoE 下更是省去 $12 k b s h$），以 **<1% FLOPs** 再砍掉近一半残余激活，且全程**零额外 TP 通信**！

### 激活卸载到主机内存（CPU Activation Offloading）
另一条突破帕累托前沿的路线：用独立 Copy Stream 在算第 $l$ 层时异步把第 $l-1$ 层激活经 PCIe 拷至 Pinned Host RAM，反向提前 1 层预取回 HBM。只要满足：
$$T_{\text{PCIe}} = \frac{M_{\text{offload, layer}}}{\text{BW}_{\text{PCIe}}} \;\le\; T_{\text{comp, layer}}$$
（H100 PCIe Gen5 ×16 单向 ~50 GB/s，卸载 150 MB 约 3 ms），即可实现 **0% 算力损失换显存**！注意单机 8 卡共享主机 DDR5/PCIe Root 时需控制并发量，常采用“部分层 Offload + 部分层 Selective”组合。

---

## 四、高频面试追问（Interview Follow-ups）

1. **Q：激活重计算时如何保证前向与重算阶段的 Dropout 掩码完全一致？**  
   A：进入检查点前快照保存 CUDA RNG 状态（Seed + Offset），反向重算前精确恢复该状态，确保随机数序列逐比特一致。
2. **Q：为何推荐 `torch.utils.checkpoint(..., use_reentrant=False)`？**  
   A：旧版 `use_reentrant=True` 要求至少一个输入 `requires_grad=True`（LoRA 冻结底座时静默丢梯度）且易导致 `torch.compile` 断图；新版基于 Saved Tensor Hooks，完美兼容 LoRA、FSDP2 和全图编译。
3. **Q：1F1B 流水线下如何配合差异化重计算？**  
   A：Stage 0 缓存 $p$ 份激活显存吃紧，Stage $p-1$ 仅存 1 份但 LM Head 计算重；仅对前几个 Stage 开重计算、后几个 Stage 关闭，可同时压低峰值显存并消除尾 Stage 算力短板。
