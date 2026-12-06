# CUDA 进阶专题：定点量化误差来源与整数矩阵乘展开

> 本文为 [Day 59 量化基础](./README.md) 的底层数值与硬件执行深挖专题，跳过对称/非对称与 per-tensor/per-channel 的基础概念，直击**量化误差的数学分解**、**整数 GEMM 零点交叉项展开**、**INT32 累加器溢出防护**与**纯整数重定量化移位**。关联阅读：[Day 53 推理量化](../day53_inference_quant/README.md)｜[Day 60 PTQ 校准](../day60_ptq_calibration/README.md)｜[Day 91 Tensor Core WMMA](../day91_tensor_core_wmma/README.md)。

---

## 1. 量化误差的严格数学分解：舍入误差 vs 裁剪误差

在定点均匀量化中，设截断阈值区间为 $[\alpha, \beta]$，位宽为 $b$，步长 $s = \frac{\beta - \alpha}{2^b - 1}$。输入分布 $p(x)$ 经量化再反量化后得到 $\hat{x}$，总均方误差（MSE）可严格拆分为两项正交来源：

$$\mathbb{E}\left[(x - \hat{x})^2\right] = \underbrace{\int_{\alpha}^{\beta} (x - \hat{x})^2 p(x)\,dx}_{\text{舍入误差 (Rounding Error)}} + \underbrace{\int_{-\infty}^{\alpha} (x - \alpha)^2 p(x)\,dx + \int_{\beta}^{+\infty} (x - \beta)^2 p(x)\,dx}_{\text{裁剪误差 (Clipping Error)}}$$

### 1.1 高分辨率均匀噪声假设与 SQNR

当 $s$ 足够小（如 INT8）且 $p(x)$ 在单步长内近似平稳时，区间内舍入误差 $e = x - \hat{x} \sim \mathcal{U}(-s/2, s/2)$，其二阶矩为经典结论：

$$\mathbb{E}[e_{\text{round}}^2] = \frac{1}{s}\int_{-s/2}^{s/2} e^2\,de = \frac{s^2}{12}$$

每增加 1 bit，步长 $s$ 减半，舍入方差降为 $1/4$，信噪比（SQNR）提升 $10\log_{10}(4) \approx \mathbf{6.02\text{ dB/bit}}$。但此结论在 **INT4 甚至 INT2** 下会显著失效：此时 $s$ 较大，量化噪声与原始信号强相关，不再满足白噪声假设。

### 1.2 截断边界的帕累托权衡

```
总误差 E[(x-x̂)²]
  ▲
  │ \                         /  s²/12 随区间宽度平方增长
  │  \ 裁剪误差主导           /   （舍入误差主导）
  │   \                      /
  │    \                    /
  │     `-----( 最优点 )---'
  └──────────────────────────────► 截断阈值 β
        过紧(Clip)        过松(MinMax)
```

| 误差分量 | 对步长 $s$ 的依赖 | 主导场景 | 工程抑制手段 |
|---|---|---|---|
| **舍入误差** | $\propto s^2 / 12$ | MinMax 校准遇离群值、位宽 $\le 4\text{ bit}$ | per-channel / per-group 缩小局部 $s$、Percentile 裁剪 |
| **裁剪误差** | 随尾分布质量指数衰减 | 强长尾激活（LLM 离群通道）、阈值过紧 | SmoothQuant 通道缩放、混合精度回退（保留 FP16） |

---

## 2. 整数矩阵乘（Quantized GEMM）展开与硬件甜蜜点

设矩阵乘 $Y = X W$，其中 $X \in \mathbb{R}^{M \times K}, W \in \mathbb{R}^{K \times N}$。采用最通用的**双非对称量化**：
$$X \approx s_x (Q_x - z_x), \quad W \approx s_w (Q_w - z_w)$$

将 $Y_{i,j} = \sum_{k=1}^{K} X_{i,k} W_{k,j}$ 展开，得到完整的整数矩阵乘分解式：

$$Y_{i,j} \approx s_x s_w \Bigg( \underbrace{\sum_{k=1}^{K} Q_{x,ik} Q_{w,kj}}_{\text{① 核心 INT8 GEMM}} - \underbrace{z_x \sum_{k=1}^{K} Q_{w,kj}}_{\text{② 仅依赖权重}} - \underbrace{z_w \sum_{k=1}^{K} Q_{x,ik}}_{\text{③ 依赖输入激活！}} + \underbrace{K z_x z_w}_{\text{④ 常量}} \Bigg)$$

### 为什么「权重对称 + 激活非对称」是工业界硬件甜蜜点？

逐项审视上述 4 项的**运行时访存与计算代价**：

| 展开项 | 计算复杂度 | 能否离线预计算？ | 硬件执行影响 |
|---|---|---|---|
| ① $\sum_k Q_{x,ik} Q_{w,kj}$ | $O(MNK)$ | 否 | 直接走 `dp4a` 或 INT8 Tensor Core（`mma.s32.s8.s8.s32`） |
| ② $-z_x \sum_k Q_{w,kj}$ | $O(KN)$ | **可以！** | 权重静态已知，预先算出每列和向量 $C_w[j]$，在 Epilogue 折叠进 Bias |
| ③ $-z_w \sum_k Q_{x,ik}$ | $O(MK)$ | **不能！** | 激活是动态的，每次推理必须多扫一遍 $Q_x$ 算行和，破坏 Kernel 融合与带宽 |
| ④ $+K z_x z_w$ | $O(1)$ | **可以！** | 标量常数，直接吸收进 Bias |

**核心结论**：令**权重采用对称量化（$z_w = 0$）**，立刻彻底消除最昂贵的动态项 ③ 与常量项 ④！而激活保留非对称（$z_x \neq 0$）仅多出一项可完全离线预计算的列和偏移 ②，在几乎零运行时开销的前提下，完美适配 ReLU/GELU/SiLU 等非对称激活分布。若权重同时采用 **per-channel** 量化（每输出列独立 $s_{w,j}$），只需把 Epilogue 中的标量缩放 $s_x s_w$ 替换为按列广播向量 $s_x \cdot s_w[j]$，不增加内层主循环任何指令。

---

## 3. INT32 累加器溢出防护与指令级现实

在 CUDA 硬件上，INT8 乘加通常由两类底层指令驱动：
- **SIMT 路径**：`__dp4a(a, b, c)`（4 路 INT8 点积累加到 INT32，单指令 4 MAC）。
- **Tensor Core 路径**：PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`（Ampere/Ada/Hopper，INT32 累加）。

### 3.1 累加器是否会溢出？

- 若 $Q_x, Q_w \in [-127, 127]$，单次乘积上界为 $127^2 = 16,129$；若使用 $[-128, 127]$，上界为 $(-128)^2 = 16,384$。
- INT32 最大正值为 $2^{31}-1 = 2,147,483,647$。
- 理论上连续累加不溢出的最大归约维长度为：
  $$K_{\max} = \left\lfloor \frac{2^{31}-1}{16,384} \right\rfloor = 131,071$$
- 常规 Linear / Conv 的 $K$ 在 $10^2 \sim 10^4$ 量级，**INT32 几乎不会溢出**；但某些超大 3D 卷积、极长序列跨维归约或 **INT16×INT16→INT32**（单积高达 $2^{30}$，仅累加 2 次即溢出！）场景下，必须切分 $K$ 维并在 FP32 中做外层累加（Split-K FP32 Reduction）。
- **饱和 vs 回绕陷阱**：x86 AVX-512 VNNI（`vpdpbusd`）与部分 ARM/NPU 的 16-bit 中间累加器存在**非对称溢出风险**（当两输入同为 `-128` 时，`(-128)*(-128) + (-128)*(-128) = 32768` 直接超出 `int16` 上限 `32767`！）。这就是为什么对称权重量化**强烈建议限制在 `[-127, 127]`（对称裁剪掉 `-128`）**的底层硬件原因之一。

---

## 4. 纯整数重定量化（Requantization）与定点移位

在 TensorRT / TFLite / NPU 等全整数推理管线中，INT32 累加结果 $A_{i,j}$ 需要映射回下一层的 INT8 激活 $Q_y$：

$$Q_{y,ij} = \text{clip}\left(\text{round}\left( M \cdot (A_{i,j} + B_{\text{int32}, j}) \right) + z_y,\ q_{\min},\ q_{\max}\right), \quad M = \frac{s_x s_w}{s_y}$$

因为 $M \in (0, 1)$ 通常是极小浮点数，为避免在端侧无 FPU/低性能 FP32 单元上执行浮点除法，标准做法是将 $M$ 离线分解为 **32-bit 定点尾数 $M_0 \in [2^{30}, 2^{31}-1]$ 与右移位数 $n \ge 0$**：

$$M = 2^{-n} \cdot \frac{M_0}{2^{31}}$$

```cpp
// 纯整数重定量化：无浮点乘法、无除法的 Rounding-to-Nearest 定点缩放
__device__ __forceinline__ int8_t requantize_int32_to_int8(
    int32_t acc, int32_t m0, int shift, int32_t zp_y) {
    // 1. 64-bit 有符号乘积 + 四舍五入偏置（等价 ARM SQRDMLH / CUDA __mulhi 变体）
    int64_t prod = static_cast<int64_t>(acc) * static_cast<int64_t>(m0);
    int32_t nudge = (prod >= 0) ? (1 << 30) : (1 - (1 << 30));
    int32_t high32 = static_cast<int32_t>((prod + nudge) >> 31);

    // 2. Rounding-Divide-by-Power-of-Two (向最近整数舍入，消除截断偏移)
    int32_t mask = (1 << shift) - 1;
    int32_t remainder = high32 & mask;
    int32_t threshold = (mask >> 1) + (high32 < 0 ? 1 : 0);
    int32_t res = (high32 >> shift) + (remainder > threshold ? 1 : 0);

    // 3. 加零点并饱和裁剪到 [-128, 127]
    int32_t q = res + zp_y;
    return static_cast<int8_t>(max(-128, min(127, q)));
}
```

> **GPU vs 端侧 NPU 差异**：在现代 NVIDIA GPU（Turing/Ampere/Hopper）上，由于 FP32 乘加单元与 Tensor Core 并行且 Epilogue 计算占比极低，CUDA/TensorRT 往往直接在 Epilogue 中把 INT32 转为 FP32 乘以 `scale` 并融合 Activation（如 SiLU/ReLU），反而比 64-bit 整数定点移位更快；而定点移位则是移动端 ARM NEON、DSP 与专有 NPU 的硬性标准。

---

## 5. 面试高频深挖 Q&A

1. **Q：为什么同样是 8bit，权重用 `[-127, 127]` 而激活常用 `[-128, 127]` 或 `[0, 255]`？**
   - **答**：除对称性外，权重去掉 `-128` 可彻底规避部分硬件 16-bit 中间点积 `(-128)*(-128)` 的饱和溢出陷阱（如 x86 AVX2/VNNI 的 `vpmaddubsw` 饱和坑）；而激活采用非对称 `[0, 255]` 或 `[-128, 127]` 是为了吃满 ReLU/SiLU 单边分布的动态范围，且只要权重 $z_w=0$，激活零点不会引入昂贵的运行时行和项。
2. **Q：如果权重和激活都做 per-channel 量化，GEMM 还能直接用整数加速吗？**
   - **答**：**只有权重沿输出通道 $N$、激活沿 Token/Batch 维 $M$ 做 per-channel 时才能高效提取到 GEMM 之外**！若任何一方沿归约维 $K$ 做逐通道缩放（且未做 group 分块），$s_{x,k} s_{w,k}$ 无法提出 $\sum_k$ 求和号，被迫退化为每次乘加都反量化，彻底丧失 INT8 Tensor Core 算力优势。
3. **Q：Bias 应该用什么精度量化？**
   - **答**：工业界统一将 Bias 量化为 **INT32**，且强制令 $s_{\text{bias}} = s_x \cdot s_w,\ z_{\text{bias}} = 0$。因为 Bias 参数量极小（仅 $N$ 个元素），用 INT32 既几乎不占显存，又能与 GEMM 累加器量纲严格对齐，直接整数相加而不损失任何精度。
