# CUDA 进阶专题：Fused MLP 前反向融合不对称性与 SwiGLU 重计算权衡

> 关联主线：[Day 45 实践说明](./README.md) · 前置关联：[Day 42 Triton GEMM](../day42_triton_matmul/CUDA-进阶专题-Triton-GEMM的L2Swizzle与Autotune调参法则.md) · 衔接框架：[Day 46 Triton 接入 torch.compile](../day46_triton_torch_integration/CUDA-进阶专题-Triton接入torch-compile与FakeTensor规范.md) · 显存优化延伸：[Day 75 梯度检查点（Activation Checkpointing）](../day75_gradient_checkpoint/README.md)

[README](./README.md) 已经展示了前向 `Y = GELU(X @ W + b)` 如何把 Bias 与激活压进 GEMM Epilogue，消灭所有中间显存落地。但很多工程师一旦把这套 Fused MLP 推进**大模型训练（Training）**，立刻会撞上一堵数学墙：**前向融合极其优雅，反向融合却支离破碎！** 本文深入解剖 FFN 前反向融合的**结构性不对称**、现代 **SwiGLU** 架构的融合改造，以及工业界在「保存前激活显存」与「反向重计算」之间的量化权衡。

---

## 一、前向完美融合 vs 反向结构性不对称：为什么反向融不进去了？

先看前向与反向的数据流依赖图：

```
【前向（Forward）— 完美单写 Epilogue 融合】
  X, W ──► [GEMM 寄存器 acc] ──► (+b) ──► [Z = XW+b (仅在寄存器!)] ──► GELU(Z) ──► 仅写回 Y 到 HBM
                                          ▲
                                          └── 推理态绝不落盘，省掉一整份 [B*S, 4D] 显存读写！

【反向（Backward）— 遭遇两大结构性障碍】
  上游梯度 dY ──► 需要求 dZ = dY ⊙ GELU'(Z)
                                         ▲
                                         └── 障碍 1：GELU'(Z) 强依赖前激活 Z，但前向融合恰恰没把 Z 写进 HBM！

  拿到 dZ 后 ──► 分叉为 3 个独立输出：
                   ├─ dX = dZ @ W^T   (GEMM #1，沿 N 维归约)
                   ├─ dW = X^T @ dZ   (GEMM #2，沿 M 维归约，Tile 切分维度完全不同！)
                   └─ db = sum(dZ, 0) (沿 M 维规约)
                   ▲
                   └── 障碍 2：dZ 被两次切分方式迥异的 GEMM 共同消费，无法只留在单一 GEMM 的寄存器里！
```

### 两大障碍的本质拆解

1. **前激活缺失悖论（Pre-Activation Dependency）**：
   - 对于 ReLU，反向导数只需 1 bit 符号（甚至可以直接看输出 $Y > 0$，因为 $Y$ 与 $Z$ 同符号），无需保存 $Z$。
   - 但对于非单调平滑激活函数 **GELU / SiLU (Swish)**，导数 $\sigma'(Z)$ 无法从 $Y$ 反解（非单射），**必须依赖前激活 $Z = XW + b$**。如果前向把 $Z$ 融没了，反向根本算不出 `dZ`！
2. **双 GEMM 扇出矛盾（Dual-GEMM Fan-out）**：
   - 前向只有 1 次 GEMM，后处理 `+b` 和 `GELU` 紧贴在唯一的输出 Tile 上，天然是 **Epilogue（尾声）**。
   - 反向中 `dZ` 是 `dX = dZ @ W^T` 和 `dW = X^T @ dZ` 两个巨型矩阵乘的**共同输入**；试图把 `dZ` 计算塞进两个 GEMM 的 Prologue（序幕）意味着要把 `dZ` 算两遍，且 `dW` 还需要从 HBM 读全量 `X`，往往得不偿失。

---

## 二、现代大模型主流：SwiGLU（LLaMA / Qwen / DeepSeek）的融合形态

现代 LLM 已全面用 **SwiGLU** 替代传统 `GELU(xW1+b1)W2`：

$$\text{SwiGLU}(X) = \big(\text{SiLU}(X W_{\text{gate}}) \odot (X W_{\text{up}})\big) W_{\text{down}}$$

这里隐藏着两层极高价值的融合策略：
1. **横向权重拼接融合（Gate+Up Projection Fusion）**：把形状均为 `[D, H]` 的 $W_{\text{gate}}$ 和 $W_{\text{up}}$ 拼接为单个 `[D, 2H]` 矩阵 $W_{\text{gu}}$，一次高利用率 cuBLAS/Triton GEMM 算出 `[B*S, 2H]`，再用一个极轻量的 Triton **Fused SiLU-Mul** Kernel 读入 `(gate, up)`、片上完成 `silu(gate) * up` 写回 `[B*S, H]`。
2. **SwiGLU 反向的不对称加剧**：
   令 $g = X W_{\text{gate}}, u = X W_{\text{up}}, h = \text{SiLU}(g) \odot u$，反向需要同时产出两个梯度：
   $$dg = dh \odot u \odot \text{SiLU}'(g), \qquad du = dh \odot \text{SiLU}(g)$$
   这意味着 SwiGLU 反向必须同时读取 **`gate` 和 `up` 两份前激活**（总大小 `2 * B * S * H`），但它们可以被同一个 **Fused SwiGLU Backward Kernel** 一次读入、片上同时算出 `(dg, du)` 写回，直接把 5~6 个零碎逐元素 Kernel 压成 1 个！

```python
@triton.jit
def fused_swiglu_bwd_kernel(dh_ptr, g_ptr, u_ptr, dg_ptr, du_ptr, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    dh = tl.load(dh_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g  = tl.load(g_ptr  + offs, mask=mask, other=0.0).to(tl.float32)
    u  = tl.load(u_ptr  + offs, mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(g)
    silu_g = g * sig
    dsilu_g = sig * (1.0 + g * (1.0 - sig))  # SiLU'(g) 解析导数，全在寄存器完成！

    tl.store(du_ptr + offs, dh * silu_g, mask=mask)
    tl.store(dg_ptr + offs, dh * u * dsilu_g, mask=mask)
```

---

## 三、工程终极权衡：训练态「保存前激活」vs「选择性重计算」

面对 FFN 前反向不对称，工业界针对**推理**与**训练**形成了三种明确的分层落地方案。以一个典型 7B/8B 模型单层 FFN（`B*S = 8192` tokens，中间维 `H = 14336`，BF16 = 2B，单份激活占 **235 MB/层**，32 层合计 **7.5 GB**！）为例量化对比：

| 落地方案 | 前向行为 | 反向行为 | 显存占用（每层 FFN 激活） | 算力开销 | 适用场景 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **方案 A：纯 Epilogue 融合** | `GEMM+Bias+GELU` 只写 `Y` | 不可直接反向 | **仅存 `Y` (1×)** | 最低 | **推理（Inference）绝对最优** |
| **方案 B：双输出融合（Save `Z`）** | Fused Epilogue 同时写出 **`Z`（供反向）和 `Y`（供下层）** | 直接读 `Z` 算 Fused `dZ`，再进 `dX/dW` | 存 `Z` + `Y` (约 **2×**，SwiGLU 更达 **3×**) | **最低（无重算）** | **显存充裕、追求极致 MFU 的训练** |
| **方案 C：选择性重计算（Megatron Selective Recompute）** | 前向只存 `Z`（或只存输入 `X`），**不存 `Y`** | 反向前快速重算 `Y = GELU(Z)`（甚至连 `Z` 也重算） | **立省 33%~66% FFN 激活显存！** | 仅增 ~1~3%（若仅重算激活）或 ~15%（若重算 W1） | **长上下文 / 超大模型显存受限训练** |

### 为什么工业框架（Megatron-LM / DeepSeek / PyTorch）偏爱「重算激活而非重算 GEMM」？

- `Y = GELU(Z)` 或 `h = SiLU(g) * u` 属于纯逐元素操作，计算量不到整个 FFN 的 **1%**，但它的输出却占了整整 **235 MB/层** 的宝贵显存！
- 因此最划算的训练融合组合拳是：**前向保存 `Z`（或 `(g, u)`）而丢弃 `Y`（或由下一层 `W2` 读完立刻释放）**，或者使用 **双输出 Fused GEMM Epilogue**（cuBLASLt 原生支持 `CUBLASLT_EPILOGUE_GELU_AUX`——在写出 `Y` 的同时把 `Z` 写进 `aux_buf`，比拆成两个 Kernel 依然省掉了 1 次整张量回读 + 1 次 Kernel Launch）！

> **cuBLASLt 启示**：NVIDIA 官方库 `cuBLASLt` 专门设计了 `GELU_AUX` 与 `DGELU`（把 `dZ = dY * GELU'(Z)` 直接融进上一层 `W2` 反向 `dY = dOut @ W2^T` 的 **Epilogue** 中！），彻底绕开了“反向要算两遍 `dZ`”的死结——这正是把“后一层线性反向的 Epilogue”与“当前层激活反向”跨层拼接的高阶融合思路！

---

## 四、高频面试追问

1. **为什么 `Linear + Bias + GELU` 在推理时能融成一个 Kernel 且零中间显存，但在训练时往往不得不额外写出一个 `aux` 张量？**
   - 答：因为 GELU 的导数 $\text{GELU}'(Z)$ 依赖激活前的输入 $Z = XW + b$，且 GELU 不是单射函数、无法从输出 $Y$ 准确反推 $Z$。因此训练时要么前向把 $Z$ 作为 `aux` 顺带落盘保存，要么反向重算一遍 `XW + b`（代价是一整次昂贵的 GEMM）。
2. **为什么同样是 FFN 融合，cuBLASLt 能把 `dGELU` 融进反向 GEMM 中，它是融在哪个 GEMM 里的？**
   - 答：不是融在 `W1` 的反向（`dX1` 和 `dW1` 两个输入都需要 `dZ`，放 Prologue 会算两遍），而是融在**后一层 `W2` 反向求 `dY = dOut @ W2^T` 的 Epilogue** 中！算完 `dY` 还在寄存器时，直接读入保存的 `Z` 算出 `dZ = dY * GELU'(Z)` 并写回，随后再把 `dZ` 喂给 `W1` 的两次反向 GEMM，完美消除了 `dY` 的整张量显存往返！
3. **对于现代大模型的 SwiGLU FFN，为什么要把 `W_gate` 和 `W_up` 合并成一个 `[D, 2H]` 权重做单次 GEMM，而不是分开调两次？**
   - 答：第一，输入 `X` 只需从 HBM 读一次而非两次，在 Decode 或小 Batch 阶段直接砍半输入访存；第二，输出维度翻倍为 `2H` 后 GEMM 的并行度（Tile 数）翻倍，减少 Wave Quantization，Tensor Core 利用率显著提高；代价仅是在后处理多做一次轻量级 Fused `SiLU(gate) * up`。
4. **在显存紧张的大模型训练中，如果只允许你重算 FFN 中的一部分，你会优先重算 `GELU/SwiGLU` 激活还是重算 `Linear` GEMM？为什么？**
   - 答：绝对优先重算 `GELU/SwiGLU`（以及 LayerNorm/Softmax 等低算力高显存算子），即 Megatron-LM 提出的 **Selective Activation Recomputation**：逐元素激活的 FLOPs 占比微乎其微（<1%），但输出激活显存巨大，重算它几乎零计算代价却能释放巨量显存；重算 `Linear` GEMM 只有在显存极其匮乏时作为全局 Checkpointing 兜底（详见 [Day 75](../day75_gradient_checkpoint/README.md)）。
