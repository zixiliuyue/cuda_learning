# CUDA 进阶专题：GPU 伪随机数独立性与 Philox 引擎剖析

> **前置基础**：蒙特卡洛估算 $\pi$、Black-Scholes 期权定价与 `curand_init` 基础见 [./README.md](./README.md)。本文剖析 **Counter-based Philox4x32-10 vs XORWOW**、正态采样算法权衡、多卡跨网格可复现设计，以及突破 $O(1/\sqrt{N})$ 的 **Quasi-Monte Carlo（Sobol）**。

---

## 1. Philox4x32-10 vs XORWOW：状态体积与初始化悬崖

默认 `curandState`（即 `curandStateXORWOW_t`）是状态转移型 PRNG：为给每个 `tid` 划分不重叠子序列，`curand_init` 需执行昂贵的矩阵快幂 Jump-Ahead，在短 Kernel 中常占 **70%~90% 总耗时** 并引发 Local Memory 溢出。现代框架（PyTorch `PhiloxCudaState`、JAX、金融引擎）全面采用 **无状态计数器型 `Philox4x32-10`**：

```
XORWOW (串行状态链):  S_0 ──(Jump-Ahead 极慢)──► S_tid ──► S_{tid+1} (需存 48B 状态)
Philox4x32-10:        Key(64b: seed) + Counter(128b: subseq, offset)
                           │  [10 轮 32x32->64 乘法 + XOR，零分支无查表]
                           ▼
                      一次产出 uint4(r0, r1, r2, r3) ──► O(1) 随机跳转!
```

| 维度 | `curandStateXORWOW_t` | `curandStatePhilox4_32_10_t` |
|---|---|---|
| `curand_init` 开销 | **极慢**（矩阵跳跃，易爆 Local Mem） | **近乎为 0**（仅写 Key/Counter） |
| 单次调用产出 | 1 个 32-bit | **4 个 32-bit**（`curand_normal4` / `uniform4`） |
| 统计质量 | 少数线性测试偏弱 | **全项通过 TestU01 BigCrush** |
| 任意位置 $O(1)$ 跳转 | 不支持 | **原生 $O(1)$** |

```cpp
// Philox 向量化一次产 4 个标准正态样本 + Grid 无关严格可复现（按逻辑 sample_id 索引）
__device__ __forceinline__ float4 philox_normal4_at(uint64_t seed, uint64_t sample_id) {
    curandStatePhilox4_32_10_t st;
    curand_init(seed, /*subsequence=*/sample_id, /*offset=*/0, &st);
    return curand_normal4(&st); // 无论 1 卡还是 8 卡、任何 blockDim，结果逐比特一致！
}
```

---

## 2. 正态采样权衡：Box-Muller vs Ziggurat vs 逆 CDF

| 算法 | 原理 | GPU 表现与适用边界 |
|---|---|---|
| **Box-Muller**（cuRAND 默认） | $\sqrt{-2\ln U_1}\cos/\sin(2\pi U_2)$ 成对产出 | **零分支发散**，配 `curand_normal2/4` 发挥 SFU 吞吐，GPU 最优通用解 |
| **Ziggurat** | 256 层矩形查表拒绝采样（98.5% 快路径） | CPU 最快；GPU 上 1.5% 拒绝路径导致 **整 Warp 发散** 且查表易冲突 |
| **逆 CDF (`normcdfinvf`)** | 有理多项式逼近 $\Phi^{-1}(U)$ | 1 对 1 **保单调性**——**Sobol 拟蒙特卡洛唯一合法选择**（Box-Muller 会破坏低差异均匀性！） |

---

## 3. 突破 $O(1/\sqrt{N})$：Quasi-Monte Carlo（Sobol 低差异序列）

伪随机蒙特卡洛误差按 $O(N^{-1/2})$ 下降（精度提 10 倍需 100 倍样本）。拟蒙特卡洛（QMC）用确定性 **Sobol 低差异序列** 均匀铺满超立方体，收敛速度逼近 **$O((\log N)^d / N)$**：

```
PRNG (局部聚集+空洞, ~1/sqrt(N))       Sobol 低差异 (全局极均匀, ~(log N)^d / N)
+------------------+                   +------------------+
| .. .      ..     |                   | .  .  .  .  .  . |
|   .  ...      .  |                   |  .  .  .  .  .   |
| .      . ..      |                   | .  .  .  .  .  . |
+------------------+                   +------------------+
```

cuRAND 提供 `CURAND_RNG_QUASI_SOBOL32` / `SCRAMBLED_SOBOL32`，叠加 **对偶变量法（同时评估 $+Z$ 与 $-Z$）** 可再砍半方差。

---

## 4. Profiling 指标、工程坑与面试追问

- **NCU 观察点**：查看 `lmem__bytes`（XORWOW `curand_init` 常爆出大量 Local Memory Spill，换 Philox 后归零）与 `--ptxas-options=-v` 寄存器数（控制在 $\le 32$ 保 Occupancy）。
- **高频工程坑**：① **`curand_uniform` 返回左开右闭 `(0.0f, 1.0f]`**，写 `logf(1.0f - u)` 会撞到 `u == 1.0f` 炸出 `-inf`/`NaN`，必须写 `logf(u)`；② 多步迭代忘记递增 `offset` 导致每步生成完全相同随机数；③ 蒙特卡洛应使用 Device API 边生边算，避免用 Host API 把几 GB 随机数落盘显存再读回。

### 面试深挖 Q&A
- **Q1：为何 PyTorch CUDA Dropout 选用 Philox 而非梅森旋转（MTGP32）？**
  A：MTGP32 需要每 Block 共享庞大状态表且限制并发 Block 数；Philox 无状态、$O(1)$ 随机索引，且在 Activation Checkpointing 反向重算时只需记录一对 `(seed, offset)` 即可精确复现前向 Dropout 掩码。
- **Q2：用 `seed = base + tid` 区分线程而非 `subsequence = tid` 有什么隐患？**
  A：传统 LCG/XORWOW 对相邻种子可能产生统计相关性；应固定单一全局 `seed`，把线程/样本 ID 传入 `subsequence` 参数。
- **Q3：高维路径模拟（如 $d=1000$ 步期权）下 Sobol 会失效吗？怎么补救？**
  A：高维下 $(\log N)^d$ 分子膨胀会削弱优势；工程上需结合 **布朗桥（Brownian Bridge）** 或 PCA 将主要方差集中到前几个低维坐标上。

---

**关联学习**：[Day 08 Occupancy](../day08_occupancy/README.md) · [Day 09 并行归约](../day09_reduction/README.md) · [Day 35 Nsight 剖析](../day35_nsight_profiling/README.md)
