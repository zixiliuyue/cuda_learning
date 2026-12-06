# CUDA 进阶专题：混合精度浮点格式与动态 Loss Scaling 底层

> 本专题是 [Day 26 README](./README.md) 的数值分析与工程底层延伸。基础 `half`/`__hadd` 用法与 AMP 概念请直接参阅主教程；下文深入 IEEE 754 浮点位宽边界、FP16 梯度下溢 vs BF16 权重吞噬的精确数学条件、`GradScaler` 无 CPU 同步的 GPU 状态机，以及 FP8 延迟缩放机制。
>
> **关联天数**：[Day 59 量化基础](../day59_quant_basics/README.md) · [Day 62 LLM 量化](../day62_llm_quant/README.md) · [Day 91 Tensor Core WMMA](../day91_tensor_core_wmma/README.md)

---

## 1. 主流深度学习浮点格式位宽与数值边界全景

决定一个浮点格式能否稳健训练的核心矛盾只有两个：**动态范围（由指数位 $E$ 决定）** 与 **相对精度（由尾数位 $M$ 决定）**。

```text
FP32  (32b): [S:1][   E:8   ][         M:23         ]   Bias=127
TF32  (19b): [S:1][   E:8   ][   M:10   ]               Bias=127  (Tensor Core 内部计算格式)
BF16  (16b): [S:1][   E:8   ][  M:7  ]                  Bias=127  (截断 FP32 低 16 位)
FP16  (16b): [S:1][ E:5 ][   M:10   ]                   Bias=15
E5M2   (8b): [S:1][ E:5 ][M:2]                          Bias=15   (FP8 反向梯度专用)
E4M3   (8b): [S:1][E:4][ M:3 ]                          Bias=7    (FP8 前向权重/激活专用，无 Inf)
```

| 格式 | 位宽 $(S,E,M)$ | Bias | 最大正规数 (Max) | 最小正规数 ($2^{1-\text{Bias}}$) | 最小次正规数 (Subnormal) | 机器精度 $\epsilon=2^{-M}$ | 硬件支持起点 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP32** | 1 / 8 / 23 | 127 | $3.40 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $1.40 \times 10^{-45}$ | $1.19 \times 10^{-7}$ | 全系列 |
| **TF32** | 1 / 8 / 10 | 127 | $3.40 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $1.15 \times 10^{-41}$ | $9.77 \times 10^{-4}$ | Ampere (`sm_80`) |
| **BF16** | 1 / 8 / 7 | 127 | $3.39 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $9.18 \times 10^{-41}$ | $7.81 \times 10^{-3}$ | Ampere (`sm_80`) |
| **FP16** | 1 / 5 / 10 | 15 | $65504$ | $6.10 \times 10^{-5}$ | $5.96 \times 10^{-8}$ | $9.77 \times 10^{-4}$ | Pascal/Volta |
| **FP8 E5M2** | 1 / 5 / 2 | 15 | $57344$ | $6.10 \times 10^{-5}$ | $1.53 \times 10^{-5}$ | $0.25$ | Ada/Hopper (`sm_89`/`90`) |
| **FP8 E4M3** | 1 / 4 / 3 | 7 | $448$ | $1.56 \times 10^{-2}$ | $1.95 \times 10^{-3}$ | $0.125$ | Ada/Hopper (`sm_89`/`90`) |

> **细节注意**：FP8 E4M3 放弃了 IEEE 754 的 `Inf` 表示，将全 1 指数位 `1111` 中除了 `1111_111`（保留为 NaN）以外的编码全部用来表示有限数，从而将上限从 $240$ 提升到 **$448$**（多榨出近 1 个二进制数量级的范围）。

---

## 2. 数学剖析：FP16 梯度下溢 vs BF16 权重吞噬（Swamping）

### 2.1 为什么 FP16 必须 Loss Scaling，而 BF16 不需要？
反向传播中，统计真实深度网络（ResNet / Transformer）的激活梯度分布会发现，大量有效梯度落在 $2^{-30} \sim 2^{-15}$ 区间：
- **FP16 的致命短板**：最小正规数仅为 $2^{-14} \approx 6.1 \times 10^{-5}$，即便借助次正规数（Subnormal），绝对值小于 $2^{-24} \approx 5.96 \times 10^{-8}$ 的梯度也会直接**下溢归零（Flush to Zero）**，导致早期层梯度彻底消失、训练不收敛。
- **Loss Scaling 的几何意义**：将标量 Loss 乘以 $S = 2^k$（例如 $S=2^{16}$），由于链式求导的线性性，所有反向梯度均被等比放大 $2^k$ 倍——在浮点表示上相当于**无损平移指数位**，把原本掉出 FP16 下界的梯度整体向右“推”进 $[2^{-14}, 2^{15}]$ 的安全表示窗口内。
- **BF16 为什么免疫梯度下溢**：BF16 完整继承了 FP32 的 8-bit 指数位（下限 $10^{-38}$），与 FP32 拥有完全相同的动态范围，因此训练时无需 Loss Scaling。

### 2.2 为什么即便用了 BF16，仍然需要 FP32 Master Weights？
很多人误以为“BF16 范围够大，优化器直接用 BF16 存权重不就行了？”——这会触发严重的 **Swamping（大数吃小数）** 现象！

在浮点加法 $w_{\text{new}} = w - \eta g$ 中，设权重 $w$ 处于量级 $[2^e, 2^{e+1})$，则该区间相邻两个可表示浮点数的最小间距（ULP，Unit in the Last Place）为：
$$\text{ULP}(w) = 2^{e - M}$$
按 IEEE Round-to-Nearest-Even 规则，只要更新步长满足：
$$|\eta g| < \frac{1}{2}\text{ULP}(w) = 2^{e - M - 1}$$
则 $w - \eta g$ 舍入后**精确等于 $w$**，本次梯度更新被彻底吞噬！

代入典型 LLM 训练参数验证（权重 $w \approx 0.1 \in [2^{-4}, 2^{-3})$，学习率 $\eta = 10^{-4}$，梯度 $g \approx 10^{-2}$，故更新步长 $|\eta g| = 10^{-6}$）：
- **BF16 ($M=7$)**：$\frac{1}{2}\text{ULP}(0.1) = 2^{-4 - 7 - 1} = 2^{-12} \approx 2.44 \times 10^{-4} \gg 10^{-6}$ → **100% 吞噬，权重纹丝不动！**
- **FP16 ($M=10$)**：$\frac{1}{2}\text{ULP}(0.1) = 2^{-4 - 10 - 1} = 2^{-15} \approx 3.05 \times 10^{-5} \gg 10^{-6}$ → **同样被吞噬！**
- **FP32 ($M=23$)**：$\frac{1}{2}\text{ULP}(0.1) = 2^{-4 - 23 - 1} = 2^{-28} \approx 3.73 \times 10^{-9} \ll 10^{-6}$ → **精确累积！**

> **工程延伸**：部分全 BF16 优化器（如极度省显存场景）若放弃 FP32 Master Weights，必须引入 **Stochastic Rounding（随机舍入）**，以概率 $p = \frac{|\eta g|}{\text{ULP}(w)}$ 向上跳变 1 ULP，使多步更新的期望值无偏，但仍会引入额外方差。

---

## 3. `GradScaler` 底层机制：如何做到零 CPU 同步溢出检测？

新手手写动态 Loss Scaling 时，常犯一个严重性能错误：每步反向传播后，在 CPU 端调用 `if torch.isnan(grad).any(): ...`——这会触发**每步一次的 GPU→CPU 隐式同步（`cudaMemcpyDtoH` + Stall）**，彻底摧毁异步发射流水线。

PyTorch `GradScaler` 的核心设计是将 **Unscale、Inf/NaN 检测、条件跳过更新、Scale 更新** 全部下沉为**纯 GPU 异步 Kernel 链**，全程维护两个常驻显存的 1 元素张量：`scale`（FP32）与 `found_inf`（FP32，0 或 1）：

```text
  Forward (FP16) ──► loss * scale ──► Backward (FP16 梯度已放大)
                                            │
                                            ▼
               ┌────────────────────────────────────────────────────────┐
               │ Kernel 1: _amp_foreach_non_finite_check_and_unscale_   │
               │   1. 对每个梯度 g[i]: tmp = g[i] * inv_scale (FP32)     │
               │   2. if (!isfinite(tmp)) atomicAdd(found_inf, 1.0f)    │
               │   3. 写回 unscaled 梯度（全程无 CPU 同步）               │
               └────────────────────────────────────────────────────────┘
                                            │
                                            ▼
               ┌────────────────────────────────────────────────────────┐
               │ Kernel 2: Optimizer Step (AdamW CUDA Kernel)           │
               │   入口直接判断: if (*found_inf > 0.0f) return;          │
               │   (GPU 端空跑跳过更新，保护 FP32 Master Weights 不被污染) │
               └────────────────────────────────────────────────────────┘
                                            │
                                            ▼
               ┌────────────────────────────────────────────────────────┐
               │ Kernel 3: _amp_update_scale_                           │
               │   if (*found_inf > 0):                                 │
               │       scale *= backoff_factor (默认 0.5); tracker = 0  │
               │   else if (++tracker >= growth_interval (默认 2000)):  │
               │       scale *= growth_factor (默认 2.0); tracker = 0   │
               └────────────────────────────────────────────────────────┘
```

### 底层 Fuse Unscale + Inf Check 核心 CUDA 逻辑

```cpp
__global__ void unscale_and_check_inf_kernel(
    float* __restrict__ grads, int n,
    const float* __restrict__ inv_scale,
    float* __restrict__ found_inf)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool local_inf = false;
    float s = *inv_scale;

    for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
        float val = grads[i] * s;
        if (!isfinite(val)) local_inf = true;
        grads[i] = val;
    }
    // Warp 级聚合后再写全局标志，避免大量线程同时争抢同一原子地址
    if (__any_sync(0xFFFFFFFF, local_inf)) {
        if ((threadIdx.x & 31) == 0) *found_inf = 1.0f; // 幂等写 1.0f 即可，无需 atomicAdd
    }
}
```

> **细节洞见**：向 `found_inf` 写常量 `1.0f` 是**幂等写（Idempotent Store）**，在 GPU 上甚至无需 `atomicAdd`，只需 Warp 级 `__any_sync` 规约后由 Lane 0 执行一次普通 Store，极大减轻 L2 写热点争抢。此外，梯度裁剪（`clip_grad_norm_`）**必须在 `scaler.unscale_(optimizer)` 之后执行**，否则是在放大后的梯度空间做裁剪，阈值完全失效。

---

## 4. 进阶演进：FP8 混合精度与 Delayed Scaling（Hopper / Blackwell）

从 H100 (`sm_90`) 开始，FP8 Tensor Core 带来相对 FP16 的 2× 峰值算力，但 8-bit 的范围极窄（E4M3 仅 448），单个全局 Loss Scale 根本无法覆盖不同层、不同张量之间跨越数个数量级的数值分布。

NVIDIA Transformer Engine 采用 **Per-Tensor Delayed Scaling（逐张量延迟缩放）**：
1. **混合格式分工**：前向激活 $X$ 与权重 $W$ 用 **E4M3**（尾数多 1 bit，精度优先）；反向梯度 $dY$ 用 **E5M2**（指数多 1 bit，动态范围优先）。
2. **为什么必须“Delayed（延迟）”**：若实时扫描当前张量求 $\text{amax} = \max|X|$ 再量化，需要额外多读一遍显存（内存带宽翻倍且打断融合）。Delayed Scaling 在当前迭代写出 FP8 张量的**同时**，顺手在寄存器中归约记录本轮的 `amax` 存入历史环形缓冲（`amax_history_len`，如 16 或 1024 步）；**下一轮迭代**直接用历史最大 `amax` 算出缩放因子 $S = \frac{\text{FP8\_MAX}}{\text{amax}_{\text{hist}} \cdot 2^{\text{margin}}}$，零额外访存开销。
3. **细粒度趋势（Blackwell MXFP8 / DeepSeek-V3）**：Per-Tensor 缩放易受单个异常值（Outlier）拖累；新一代方案演进为 **Tile-wise（1×128 / 128×128）或 Microscaling（每 32 元素共享一个 8-bit 指数尺度因子 E8M0）**，由 Blackwell Tensor Core 硬件原生融合反缩放。

---

## 5. 工程踩坑与高频面试追问

### 典型工程陷阱
- **归约类算子必须强制 FP32 累加**：`Softmax`（`exp(x)` 极易超出 FP16 上限 65504 变成 `Inf`）、`LayerNorm`/`RMSNorm`（方差平方和溢出与大数吃小数）、`CrossEntropy`、长序列点积累加器（Tensor Core 内部 `MMA` 指令自带 **FP16 输入 → FP32 累加器**，切忌手写纯 `half` 累加循环！）。
- **多卡 DDP 与 `GradScaler` 的同步要求**：各卡的 `found_inf` 只需反映 AllReduce **之后**的梯度状态，因为 AllReduce 若在任意一张卡上产生了 `Inf`/`NaN`，会迅速传播到所有卡，天然保证所有 Rank 一致跳过该步、保持权重同步。

### 高频面试追问
1. **Q：为什么 Tensor Core 计算 FP16 矩阵乘时，输入是 FP16，但累加器几乎总是选 FP32？**
   - **A**：一方面，当矩阵内维 $K=4096$ 时，纯 FP16 累加会因舍入误差累积与中间和超过 65504 严重失真；另一方面，在硬件面积与带宽账本上，累加器驻留在 SM 寄存器中，**不增加 HBM/SMEM 流量**，且 FP16→FP32 累加的 Tensor Core 吞吐在多数数据中心卡（V100/A100/H100）上与纯 FP16 累加完全相同（消费级卡如 RTX 4090 则对 FP16 累加有 2× 差异，需注意硬件规格）。
2. **Q：开启 AMP 后，为什么显存占用往往只下降 25%~40%，而不是严格减半？**
   - **A**：因为省下来的是**前向激活值（Activations）**，而模型静态状态（以 AdamW 为例）仍包含：FP16 参数（2B）+ FP16 梯度（2B）+ FP32 Master Weights（4B）+ FP32 一阶矩 $m$（4B）+ FP32 二阶矩 $v$（4B）= **16 Bytes/参数**，与纯 FP32 训练的 16 Bytes/参数（参数+梯度+$m$+$v$ 各 4B）几乎持平！显存大头节省来自于大 Batch / 长序列下的激活值减半。
3. **Q：如果在训练初期观察到 `GradScaler` 的 `scale` 一路跌到 `1.0` 甚至触发 NaN 崩溃，排查顺序是什么？**
   - **A**：① 检查自定义算子是否在 `autocast` 下误用 FP16 计算 `exp`/`pow`/大数平方；② 检查数据集中是否混入 `NaN`/`Inf` 或极端异常标签；③ 检查学习率 Warmup 是否过激导致早期梯度爆炸（超过 65504）；④ 若硬件支持（Ampere+），直接切换 **BF16** 往往能立刻排除动态范围问题，定位真病灶。
