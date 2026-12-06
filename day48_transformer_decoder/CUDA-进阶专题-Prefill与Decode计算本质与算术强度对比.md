# CUDA 进阶专题：Prefill 与 Decode 计算本质与算术强度对比

> 关联：[Day 48 README](./README.md) · 下一篇：[Day 49 KV Cache 与 MLA](../day49_kv_cache/CUDA-进阶专题-KV-Cache显存精算与MHA到MLA压缩演进.md) · 协同：[Day 54 算子融合](../day54_fused_inference/CUDA-专题3-算子融合（Kernel%20Fusion）实战案例.md)

---

## 一、Roofline 基准：两阶段为何差出两个数量级？

Prefill 与 Decode 复用同一套 Decoder 权重，但 Roofline 算术强度 $I = \frac{\text{FLOPs}}{\text{Bytes}}$ 决定了完全不同的硬件瓶颈：

| 硬件 | FP16 稠密峰值算力 | 显存带宽 | FP16 拐点 $I^*_{\text{ridge}}$ |
| :--- | :---: | :---: | :---: |
| **H100 SXM5** | 989 TFLOPS | 3.35 TB/s (HBM3) | **~295 FLOPs/Byte** |
| **A100 80GB SXM** | 312 TFLOPS | 2.04 TB/s (HBM2e) | **~153 FLOPs/Byte** |
| **RTX 5060 Ti 16GB** | ~95 TFLOPS (FP16 acc) / ~48 (FP32 acc) | 0.448 TB/s (GDDR7) | **~212 / ~106 FLOPs/Byte** |

---

## 二、线性层（GEMM）的严格 FLOPs vs Bytes 推导

对单层线性投影 $Y = XW$（$X \in \mathbb{R}^{M \times d},\; W \in \mathbb{R}^{d \times d}$，单元素字节数 $b$，FP16 为 $b=2$）：
- $\text{FLOPs} = 2 M d^2$；$\text{Bytes} = b(d^2 + 2Md)$（读 $W$、读 $X$、写 $Y$）；
- 精确算术强度：

$$I_{\text{linear}}(M) = \frac{2 M d^2}{b(d^2 + 2Md)} = \frac{2M}{b\left(1 + \frac{2M}{d}\right)}$$

### 1. Prefill（$M = B \cdot S$）：Compute-Bound
取 $d=4096, B=1, S=1024$（FP16）：$\text{FLOPs} = 2 B S d^2 \approx 34.4\text{ GFLOPs}$，$\text{Bytes} \approx 50.3\text{ MB}$，得 $I = \frac{1024}{1 + 0.5} \approx \mathbf{683\text{ FLOPs/Byte}} \gg 295$。只要 $B \cdot S \ge 400$，所有线性层（QKV、$W_O$、SwiGLU）均已打满 Tensor Core。

### 2. Decode（$M = B$）：Memory-Bound 与饱和批大小 $B^*$
每步仅算 1 个新 token，$\text{FLOPs} = 2 B d^2$。当 $B \ll d$ 时权重读取 $b d^2$ 独占带宽：

$$I_{\text{decode}} \approx \frac{2B}{b} \xrightarrow{\text{FP16 } (b=2)} I_{\text{decode}} \approx B \text{ FLOPs/Byte}$$

保留分母修正项，令 $I_{\text{linear}}(B^*) = I^*_{\text{ridge}}$ 解得打满 Tensor Core 的批大小阈值：

$$B^* = \frac{b \cdot I^*_{\text{ridge}}}{2 - \frac{2 b \cdot I^*_{\text{ridge}}}{d}}$$

代入 Llama-3-8B（$d=4096$，FP16）：**H100** 需 $B^* \approx \mathbf{345}$；**RTX 5060 Ti** 需 $B^* \approx \mathbf{236}$（FP16 累加）或 **$\mathbf{112}$**（FP32 累加）。

> **核心直觉**：在 $B < B^*$ 区间内，单步耗时近似恒等于读完一遍权重的时间 $T_{\text{step}} \approx \frac{N_{\text{params}} \cdot b}{\text{BW}_{\text{HBM}}}$。把 Batch 从 1 提到 64，吞吐涨近 **64×** 而单步延迟（TPOT）几乎不变——**拐点之前，Decode Batching 几乎「免费」**。

```text
  吞吐 (TFLOPS)
    ▲               ____________________  Compute-Bound (Prefill / B > B*)
989 ┤             ╱   算力打满：增大 B 将线性抬高 TPOT
    │           ╱  ← Ridge Point I* ≈ 295 (H100 FP16)
    │ Memory  ╱
    │ Bound ╱  Decode (B=1..128)：读权重卡带宽，Batching 几乎免费
    └──────┴───────────────────────────► 算术强度 I (FLOPs/Byte)
           B* ≈ 345 (d=4096)
```

---

## 三、Attention 层反噬：大 Batch 下 Decode 依然卡带宽

线性层 $B$ 个请求**共享权重 $W$**，但 Attention 层各请求拥有**独立 KV Cache**，无法跨请求复用：

| 指标（每层 Decode） | Linear 层 | Attention 层（KV 访存） |
| :--- | :--- | :--- |
| **FLOPs** | $\approx 24 B d^2$ | $4 B S \cdot n_q d_h$（$QK^T$ + $PV$） |
| **HBM Bytes** | $\approx 12 b d^2$（与 $B,S$ 无关） | $2 b B S \cdot n_{kv} d_h$（随 $B,S$ 线性暴涨） |
| **算术强度 $I$** | $\approx 2B/b$（随 $B$ 线性增长） | $\frac{2}{b} \cdot \frac{n_q}{n_{kv}}$（**与 $B,S$ 无关！**） |

- **MHA**（$n_q=n_{kv}$，FP16）Decode Attention 算术强度恒为 **1 FLOP/Byte**；**GQA**（组大小 $g=n_q/n_{kv}=8$）将其拉升 $g$ 倍至 **8 FLOPs/Byte**，但仍严重受限于带宽；
- **瓶颈迁移点**：以 Llama-3-8B（FP16 权重 16 GB，KV 128 KB/tok）为例，当活跃总 token 数 $B \cdot S > \frac{16\text{ GB}}{128\text{ KB}} \approx \mathbf{131\text{K}}$（如 $B=32, S=4096$）时，读 KV Cache 的字节数超过读权重，Batching 不再免费，TPOT 随 $B \cdot S$ 线性恶化。

```python
def decode_roofline(params_b, d, kv_bytes_tok, tflops, hbm_tb_s, b=2.0):
    ridge = tflops / hbm_tb_s
    b_sat = (b * ridge) / (2.0 - 2.0 * b * ridge / d)
    w_bytes = params_b * 1e9 * b
    return dict(ridge=round(ridge, 1), b_sat=round(b_sat),
                min_tpot_ms=round(w_bytes / (hbm_tb_s * 1e9), 2),
                kv_crossover_tok=int(w_bytes / kv_bytes_tok))
# Llama-3-8B (FP16): H100 -> b_sat=345, min_tpot=4.78ms; RTX 5060 Ti -> b_sat=236, min_tpot=35.71ms
```

---

## 四、高频面试深挖 Q&A

1. **Q：权重做 W4A16（INT4）量化后，Decode 拐点 $B^*$ 怎么变？**  
   **A**：$b$ 从 2 降到 0.5，$I \approx 4B$ 扩大 4 倍，而算力上限仍是 FP16 Tensor Core，因此 $B^*$ 缩为原来的 ~1/4（H100 约 75~85）。超过后 W4A16 撞上算力墙，被 W8A8/FP8 反超（见 [Day 53 量化专题](../day53_inference_quant/CUDA-进阶专题-推理权重量化与KV-Cache量化精度诊断.md)）。
2. **Q：为什么超长上下文（>32K）Prefill 时，Attention 会反超 Linear 成为耗时大头？**  
   **A**：Linear 复杂度 $O(S d^2)$，Attention 复杂度 $O(S^2 d)$；当 $S > 6d$（$d=4096$ 即 $S > 24\text{K}$）后，二次项超过全部线性投影之和，必须依赖 FlashAttention-3 / 稀疏注意力优化。
3. **Q：$B=1$ 实测带宽利用率为什么常只有 65%~80%，达不到标称带宽？**  
   **A**：GEMV 的 Split-K 规约与 SM Wave Quantization 存在尾部空转，叠加每层 7~10 个小 Kernel 启动开销与同步气泡——生产必须配合 **CUDA Graph + 算子融合** 逼近硬件极限。
