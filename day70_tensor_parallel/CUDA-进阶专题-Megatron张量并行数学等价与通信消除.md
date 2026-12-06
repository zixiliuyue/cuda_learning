# CUDA 进阶专题：Megatron 张量并行数学等价与通信消除

> 导航：[本天实验](./README.md) · [Day 71 流水线并行](../day71_pipeline_parallel/CUDA-进阶专题-流水线并行气泡率推导与调度演进.md) · [Day 72 序列/上下文并行](../day72_sequence_parallel/CUDA-进阶专题-序列并行与长上下文ContextParallel辨析.md) · [Day 74 3D/4D 混合并行](../day74_3d_parallel/CUDA-专题-3D与4D混合并行硬件拓扑映射法则.md)

---

## 一、分块矩阵严格证明：为什么中间零通信？

设张量并行度为 $T$，输入 $X \in \mathbb{R}^{b \times s \times h}$ 在所有 TP rank 保持完整副本。Megatron-LM 在 MLP 与 Self-Attention 中均构造 **ColumnParallel → 局部非线性/注意力 → RowParallel** 对称结构。

### 1.1 MLP（GeLU / SwiGLU）块矩阵等价性

以 $Y = \sigma(X A) B$（$A \in \mathbb{R}^{h \times 4h}, B \in \mathbb{R}^{4h \times h}$）为例：
- **列切 $A = [A_1 \mid \dots \mid A_T]$**，rank $r$ 算 $Z_r = X A_r$。因 GeLU / SiLU 逐元素独立，满足块分配律：
  $$\sigma(X A) = [\sigma(X A_1) \mid \dots \mid \sigma(X A_T)] \triangleq [H_1 \mid \dots \mid H_T]$$
  无需任何通信即可直接喂给下一层（若中间是 LayerNorm/Softmax 等跨维规约算子则不成立）。
- **行切 $B = [B_1^\top, \dots, B_T^\top]^\top$**，利用分块矩阵内积：
  $$Y = \sum_{r=1}^{T} H_r B_r = \sum_{r=1}^{T} Y_r^{\text{partial}}$$
  仅需块末 **1 次 `AllReduce(SUM)`** 即可严格还原 $Y$。
- **SwiGLU 适配**：$Y = (\text{SiLU}(X W_{\text{gate}}) \odot (X W_{\text{up}})) W_{\text{down}}$。将 $W_{\text{gate}}, W_{\text{up}}$ 合并为单次列并行切分，逐元素乘 $\odot$ 仍完全本地闭环，$W_{\text{down}}$ 行并行后仅 1 次 AllReduce。

### 1.2 Self-Attention 与 GQA 切分硬约束

将 $W_Q, W_K, W_V$ 按 Head 列切，每 rank 完整持有 $n_q/T$ 个 Q Head 与 $n_{kv}/T$ 个 KV Head，注意力计算在 Head 内严格闭合，$W_O$ 行切后块末 **1 次 AllReduce**。
> **GQA 约束**：如 Llama-3 70B（$n_q=64, n_{kv}=8$），若 $T > n_{kv}$，KV Head 无法继续整除切分，只能多卡复制 KV 并在反向对同源 KV 副本梯度额外规约。

---

## 二、前反向共轭算子 $f / g$ 与链式法则证明

```text
Fwd:  X ─[f: Identity ]─▶ ColParallel(A_r) ─▶ σ ─▶ RowParallel(B_r) ─[g: AllReduce]─▶ Y
Bwd: dX ◀[f: AllReduce]── ColParallel(A_r) ◀─ σ' ◀─ RowParallel(B_r) ◀[g: Identity ]─ dY
```

对 $Y = \sum_{r=1}^T \sigma(X A_r) B_r$ 求偏导：
1. **RowParallel 反向（$g$ 为 Identity）**：上游梯度 $\frac{\partial \mathcal{L}}{\partial Y}$ 各卡相同，权重梯度 $\frac{\partial \mathcal{L}}{\partial B_r} = H_r^\top \frac{\partial \mathcal{L}}{\partial Y}$ 与激活梯度 $\frac{\partial \mathcal{L}}{\partial H_r} = \frac{\partial \mathcal{L}}{\partial Y} B_r^\top$ 全本地完成；
2. **ColumnParallel 反向（$f$ 为 AllReduce）**：$\frac{\partial \mathcal{L}}{\partial A_r} = X^\top \frac{\partial \mathcal{L}}{\partial Z_r}$ 本地完成，但 $X$ 扇出到 $T$ 个分支，按多元链式法则必须规约：
   $$\frac{\partial \mathcal{L}}{\partial X} = \sum_{r=1}^{T} \frac{\partial \mathcal{L}}{\partial Z_r} A_r^\top \quad \Longrightarrow \quad \text{1 次 AllReduce(SUM)}$$

**单层合计**：Attention（前 1 + 反 1）+ MLP（前 1 + 反 1）= **每层 4 次 AllReduce**。

---

## 三、通信量精算与跨机（TP > 8）崩塌机理

每次 AllReduce 同步张量 $[b, s, h]$，单层逻辑通信总量 **$4 b s h$** 元素（开启全激活重计算增至 $6 b s h$）。在 Ring AllReduce（流量系数 $2\frac{T-1}{T}$）与 BF16（2 Bytes）下，每层每卡物理流量为：

$$V_{\text{TP, layer}} = 4 \times 2\frac{T-1}{T} \cdot (2 b s h) = 16\frac{T-1}{T} b s h \text{ Bytes}$$

以 70B（$h=8192, b=1, s=4096$，单层前+反 $\approx 1.98 \times 10^{13}$ FLOPs）在 H100 上量化对比：

| 指标 | 机内 TP=8（NVLink 450 GB/s 单向） | 跨机 TP=16（IB NDR 45 GB/s 有效） |
| :--- | :---: | :---: |
| 单卡计算耗时（按 500 TFLOPS 有效） | ~4.95 ms | ~2.48 ms（算力减半） |
| 单层每卡物理通信量 / 耗时 | ~470 MB / **~1.04 ms** | ~503 MB / **~11.1 ms（暴涨 10×！）** |
| 计算 : 通信比 | **4.8 : 1（计算主导，MFU >50%）** | **0.22 : 1（彻底卡死，MFU <15%）** |

**三大崩塌根因**：① 跨机带宽骤降 10× 而计算缩半；② AllReduce 卡在层内关键路径硬阻塞；③ 切分后局部矩阵宽度 $h/T$ 过窄，Tensor Core 算术强度与 Wave 效率双跌。**铁律**：TP 严格锁死在机内 NVLink 域（8 卡或 NVL72 域）。

---

## 四、VocabParallel 与高频面试追问

- **VocabParallelEmbedding & ParallelCrossEntropy**：词表 $V \ge 128\text{k}$ 按 $V/T$ 切分，CrossEntropy 通过分布式 LogSumExp 仅 AllReduce 标量 `max` 和 `sum_exp`（$O(bs)$ 而非 $O(bsV)$），避免巨型 Logits OOM。
- **Q1：RowParallel 的 bias 为何不能在 AllReduce 前每卡直接加？**  
  A：否则求和后变成 $T \cdot b$；工程上在 AllReduce 后执行 `Fused Bias + Dropout + Residual Add`（或仅 rank 0 加）。
- **Q2：纯 TP 能切分 LayerNorm 激活显存吗？**  
  A：不能，LN/Dropout 激活在所有 TP rank 全量复制，需配合 [Day 72 Megatron SP](../day72_sequence_parallel/CUDA-进阶专题-序列并行与长上下文ContextParallel辨析.md) 零额外通信切分。
- **Q3：TP 下 Dropout 的 RNG 种子怎么管理？**  
  A：非 TP 区（Residual Dropout）各卡共用同一 RNG 种子保掩码一致；TP 区内（Attention Dropout）各卡按独立种子避免不同 Head 掩码相关。
