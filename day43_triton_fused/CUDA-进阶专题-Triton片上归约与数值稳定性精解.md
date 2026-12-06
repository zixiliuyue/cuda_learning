# CUDA 进阶专题：Triton 片上归约机制、数值稳定性与超长行分块精解

> 关联主线：[Day 43 实践说明](./README.md) · 前置关联：[Day 09 CUDA 规约](../day09_reduction/README.md) · [Day 41 Triton 编译器幕后](../day41_triton_intro/CUDA-专题-Triton编译器幕后与Block级编程心法.md) · 延伸实战：[Day 44 FlashAttention Online Softmax](../day44_triton_flash_attn/CUDA-进阶专题-Triton-FlashAttention因果掩码与反向设计.md)

[README](./README.md) 已讲清“每行一个 Program、一次读入、片上融合、只写回一次”的基本结构。但在把 Fused LayerNorm / RMSNorm / Softmax / Cross-Entropy 推向大模型生产（BF16/FP16 混合精度、128K 长上下文、150K 超大词表）时，三个底层问题会立刻浮出水面：**`BLOCK_SIZE` 与 `num_warps` 如何牵动片上归约成本**、**方差计算中的灾难性抵消（Catastrophic Cancellation）**，以及**当列数 `N > 65536` 时单趟载入爆寄存器的分块解法**。

---

## 一、`tl.sum` / `tl.max` 幕后：片上归约与 `num_warps` 黄金配比

当你在 Triton 中写下一行 `row_sum = tl.sum(x, axis=0)` 时，TTGIR 编译器会按三个硬件层次把它展开，完全对应我们在 [Day 09](../day09_reduction/README.md) 手写的归约优化：

```
单 Program 持有一整行 BLOCK_SIZE = next_power_of_2(N) 个 FP32 元素
        │
        ├─ Level 1 [线程内局部累加]  每个线程把手里 sizePerThread 个寄存器元素串行相加
        │                            （纯寄存器指令，零同步）
        ├─ Level 2 [Warp 内蝶形洗牌] 32 线程通过 5 轮 shfl.sync.bfly.b32 归约出 Warp 部分和
        │                            （无 SMEM、无屏障，~20 周期）
        └─ Level 3 [跨 Warp 归约]    各 Warp 的 Lane 0 把结果写入极小块 SMEM → bar.sync
                                     → 再做一次 Warp 洗牌并广播回全部线程
```

### 为什么 `num_warps` 不能永远写死 `4`？

`BLOCK_SIZE = triton.next_power_of_2(N)` 决定了单个 Program 需要把多少个 FP32 驻留在寄存器中（例如 Softmax/LayerNorm 往往至少需要同时持有 `x` 和 `x - mean` 或权重）。单 SM 寄存器总量有限，如果 `BLOCK_SIZE` 增大而 `num_warps` 不跟着扩大，每线程分摊的寄存器数会直线逼近 **255 上限**并触发严重的 Local Memory 溢出！

| `BLOCK_SIZE`（行宽向上取 2 的幂） | 每线程负责元素数（按推荐 Warp） | 推荐 `num_warps` | 片上归约策略建议 |
| :--- | :---: | :---: | :--- |
| $\le 1024$ | 8 ~ 16 | `4`（或 `2`） | 单趟全片上驻留（Persistent Row） |
| $2048 \sim 4096$ | 8 ~ 16 | `8` | 单趟全片上驻留（主流 Transformer `hidden_size`） |
| $8192 \sim 16384$ | 16 ~ 32 | `16` | 单趟上限临界区（注意查 `compiled.n_regs`！） |
| $32768 \sim 65536$ | 32 ~ 64 | `32`（硬上限） | 极易 Register Spill，**建议切换多趟分块归约** |
| **$> 65536$**（长序列 / 大词表） | 超限 | 固定 `4` 或 `8` | **必须改用 Looped Tiled Reduction** |

---

## 二、FP16 / BF16 数值稳定性深水区：方差抵消与 Welford 算法

### 2.1 为什么教科书公式 $\text{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$ 在深度学习中是毒药？

很多初学者为了“只遍历一遍数据”而套用单趟展开式 $\frac{1}{N}\sum x_i^2 - \mu^2$。一旦数据存在较大直流偏置（均值远大于标准差，例如残差流中常见的 $x_i \approx 1000 + \epsilon_i, \epsilon_i \sim \mathcal{N}(0, 10^{-2})$）：
- $x_i^2 \approx 10^6$，而真实的方差仅 $\approx 10^{-4}$；
- 在 FP32（有效尾数 23 bit，约 7 位十进制精度）中，$10^6 + 10^{-4}$ 的低位信息在累加阶段就被彻底截断；
- 两个近乎相等的大数相减 $\mathbb{E}[X^2] - \mu^2$ 会触发**灾难性抵消（Catastrophic Cancellation）**——轻则精度全毁，重则算出**负方差**，送进 `rsqrt(var + eps)` 直接炸出 **`NaN`**！在仅 7 位尾数的 **BF16** 下，甚至均值只需 100 就会直接崩盘。

### 2.2 三种方差算法的精度与访存权衡

| 算法 | 数学形式 | 数值稳定性 | HBM 读遍数（超长行） | 适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| 朴素单趟 $\mathbb{E}[X^2]-\mu^2$ | 一趟累加 $\sum x, \sum x^2$ | **极差（易负方差/NaN）** | 1 趟（统计） | **严禁用于 LayerNorm** |
| **中心化两趟（Two-Pass）** | 先求 $\mu$，再求 $\frac{1}{N}\sum(x_i-\mu)^2$ | **极佳** | 片上驻留 1 趟 / 超长行 2 趟 | **常规宽度 LayerNorm 首选** |
| **Welford 在线算法** | 增量维护 `(count, mean, M2)` | **极佳** | **超长行仅需 1 趟统计！** | **超大 $N$ 分块流式归约** |

### 2.3 FP32 累加铁律与 Mask 污染陷阱

在 FP16/BF16 Kernel 中，必须恪守三条数值铁律：
1. **读完立刻升 FP32**：`x = tl.load(ptr + cols, mask=mask, other=0.0).to(tl.float32)`，后续所有 `tl.sum`、`tl.max`、`tl.exp`、`tl.rsqrt` 全部在 FP32 中执行，仅在最终 `tl.store` 前转回原 dtype。
2. **不同归约配不同 `other` 哨兵值**：
   - 求和归约（`tl.sum`）必须设 `other=0.0`；
   - 最大值归约（`tl.max`，如 Softmax）必须设 **`other=-float("inf")`**（若误设 `0.0`，当整行 logits 全为负数时，最大值会被错误拉成 `0.0`！）。
3. **中心化后必须二次 Mask 清零**：执行 `diff = x - mean` 后，原本越界填充 `0.0` 的位置变成了 `-mean`！若不加 `diff = tl.where(mask, x - mean, 0.0)`，多出来的 `BLOCK_SIZE - N` 个 `(-mean)^2` 会严重污染方差。

---

## 三、超长行归约（`N > 65536`）：Looped Tiled Reduction 实战

当面对 **128K 上下文 Softmax** 或 **151,936 词表（Qwen/LLaMA-3）Fused Cross-Entropy** 时，绝不能再用 `BLOCK_SIZE = next_power_of_2(N)` 硬撑，而应固定一个温和的片上块大小（如 `BLOCK_SIZE = 4096`），用 `for` 循环分块滑过整行：

- **超长行 Softmax（Online Softmax 两趟法）**：第 1 趟循环沿列分块维护运行态 `(m_i, l_i)`（同 [Day 44](../day44_triton_flash_attn/CUDA-进阶专题-Triton-FlashAttention因果掩码与反向设计.md) 核心递推），第 2 趟直接算 `exp(x - m_i) / l_i` 写回——无需任何额外中间显存！
- **超长行 LayerNorm（分块并行 Welford / Chan's Merge 算法）**：利用 **Chan 并行合并公式**，把当前分块 $B$ 的统计量 `(n_b, mean_b, M2_b)` 数值稳定地并入全局状态 `(n_a, mean_a, M2_a)`：

$$\delta = \mu_b - \mu_a, \quad n_{ab} = n_a + n_b, \quad \mu_{ab} = \mu_a + \delta \cdot \frac{n_b}{n_{ab}}, \quad M_{2,ab} = M_{2,a} + M_{2,b} + \delta^2 \cdot \frac{n_a n_b}{n_{ab}}$$

```python
@triton.jit
def layernorm_tiled_welford_kernel(
    x_ptr, y_ptr, w_ptr, b_ptr, stride_x, stride_y, N, eps,
    BLOCK_SIZE: tl.constexpr,  # 固定 2048 或 4096，哪怕 N=131072 也零寄存器溢出！
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y

    # Pass 1: 沿列分块流式 Welford 统计全局 mean 与 M2（单趟读 HBM，无数值抵消！）
    count = 0.0
    mean = 0.0
    m2 = 0.0
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        n_b = tl.sum(mask.to(tl.float32), axis=0)          # 当前块有效元素个数
        mean_b = tl.sum(x, axis=0) / n_b
        diff_b = tl.where(mask, x - mean_b, 0.0)
        m2_b = tl.sum(diff_b * diff_b, axis=0)

        # Chan 并行合并公式（避免直接除 0）
        new_count = count + n_b
        delta = mean_b - mean
        mean = mean + delta * (n_b / new_count)
        m2 = m2 + m2_b + delta * delta * (count * n_b / new_count)
        count = new_count

    rstd = tl.math.rsqrt(m2 / N + eps)

    # Pass 2: 归一化 + 仿射变换写回（如为 RMSNorm，Pass 1 更简单，仅需累加 sum(x^2)！）
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + b
        tl.store(y_row + cols, y, mask=mask)
```

> **工业彩蛋**：这也是现代大模型（LLaMA / Qwen / DeepSeek）集体抛弃 LayerNorm、转向 **RMSNorm** 的底层原因之一——RMSNorm 无需减均值，天然不存在 $\mathbb{E}[X^2]-\mu^2$ 抵消风险，Pass 1 只需简单累加 `sum(x * x)`，指令数更少且带宽利用率更高！

---

## 四、高频面试追问

1. **同样是单趟统计，为什么 Welford 算法不会像 $\mathbb{E}[X^2]-\mu^2$ 那样在均值很大时算出负方差？**
   - 答：Welford 递推式累加的是中心化偏差平方项 $M_2 \leftarrow M_2 + (x_i - \mu_{\text{old}})(x_i - \mu_{\text{new}})$（分块合并时累加非负项 $\delta^2 \frac{n_a n_b}{n_a + n_b}$），全程都是非负小量相加，永远不会出现两个巨大正数相减，既保证非负性又避免了尾数截断。
2. **为什么计算 Softmax 归约时，越界 Mask 的 `other` 必须填 `-float("inf")` 而不能填 `0.0`？如果是全 Mask 行怎么办？**
   - 答：若填 `0.0`，当有效元素全是负数时，`tl.max` 会错选出 `0.0`，且随后 `exp(0.0) = 1.0` 会把无效列算进分母 `sum` 中导致概率总和偏小；填 `-inf` 则既不影响最大值，又满足 `exp(-inf) = 0`。但若某一行全部被 Mask 掉（有效数为 0），`max = -inf`，计算 `(-inf) - (-inf)` 会产生 `NaN`，需对全掩码行特判置零。
3. **当词表大小 `V = 151,936` 需要写 Fused Cross-Entropy 时，为什么直接 `BLOCK_SIZE = next_power_of_2(V) = 262144` 会崩溃或极慢？**
   - 答：262,144 个 FP32 占 1 MB，远超单个 SM 的全部寄存器文件总容量（256 KB）！Triton 即使强行编译通过也会产生灾难性的 Local Memory Spill，带宽跌到个位数百分比。必须采用固定 `BLOCK_SIZE = 4096` 的 Looped Tiled Online Softmax，两趟扫描即可在极低寄存器占用下达到 >80% HBM 带宽峰值。
4. **既然 Looped Tiled Reduction 需要读两遍全局显存，为什么它在大 `N` 下反而比“单趟读入但发生寄存器溢出”快得多？**
   - 答：寄存器溢出本质上是在片外 L1/L2/HBM 上为每个中间变量反复做非合并的局部读写，访存放大倍数远超 2× 且破坏流水线；而规范的 Looped Tiled 两趟扫描每次都是 100% 合并 128-bit 向量化读，且能维持高 Occupancy 完美隐藏 HBM 延迟。
