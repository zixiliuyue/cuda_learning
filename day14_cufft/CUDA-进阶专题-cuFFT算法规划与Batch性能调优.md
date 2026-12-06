# CUDA 进阶专题：cuFFT 算法规划与 Batch 性能调优

> **前置基础**：`cufftPlan1d`、`cufftExecC2C` 及逆变换除以 $N$ 见 [./README.md](./README.md)。本文深入 cuFFT 底层分解快路径与 Bluestein 悬崖、Stockham 异地/就地差异、Plan 复用与外部 WorkArea、`cufftPlanMany` 步长公式，以及 R2C/C2R 半频谱布局。

---

## 1. Radix-2/3/5/7 快路径 vs 质数长度 Bluestein 悬崖

cuFFT 性能极度依赖长度 $N$ 的质因数分解，仅当 $N = 2^a 3^b 5^c 7^d$ 时命中寄存器级手调微内核：

```
长度 N
  ├─ 仅含因子 {2,3,5,7} ──► Stockham 混合基快路径（片内融合，逼近 DRAM 峰值带宽）
  └─ 含大质因子(如质数) ──► Bluestein (Chirp-Z) 线性卷积：
                             补零至 M >= 2N-1 (2的幂) → 3 次 FFT(M) + 2~4x WorkArea → 慢 5x~15x!
```

| 长度特征 | 典型样例 | 底层路径 | 相对耗时 | 临时显存 |
|---|---|---|---|---|
| $2^a$ | `1048576` ($2^{20}$) | Pure Radix-2/4/8 Stockham | **1.0x** | 极小 / 0 |
| $2^a 3^b 5^c 7^d$ | `1080000` | Mixed-Radix Stockham | 1.1x~1.4x | 小 |
| 含中质数 (11~127) | `1048578` | Rader / 通用混合基 | 2.0x~4.0x | 中 |
| 大质数 | `1048573` | **Bluestein** | **6.0x~15.0x** | **2x~4x 输入** |

> **铁律**：雷达、音频、图像卷积等可补零场景，务必把 $N$ 向上凑齐到最近的 $2^a 3^b 5^c 7^d$。

---

## 2. Stockham 自排序：Out-of-Place vs In-Place

传统 Cooley-Tukey 的位反转（Bit-Reversal）在 GPU 上导致严重非合并访存。cuFFT 采用 **Stockham 自排序算法**，每级蝶形自动置换，全局访问高度合并：
- **Out-of-Place（`d_in != d_out`）**：天然契合 Stockham 乒乓读写，中大规模常可省去内部额外拷贝。
- **单 Kernel 融合界限**：1D FFT 长度 $\le 4096\sim 8192$ 时可在 Shared Memory + 寄存器内 **单趟完成（1 读 1 写）**；超限后拆为 Four-Step/Six-Step 多趟，伴随全局转置（流量涨至 2~3 倍）。

---

## 3. Plan 开销、复用与外部 WorkArea 接管

`cufftPlan*` 会生成调度图、预计算旋转因子并隐式调用 `cudaMalloc`（**会阻塞全设备流**）。生产代码必须按 `(dims, batch, type, stride)` 缓存 Plan，并用外部内存池接管 WorkArea：

```cpp
cufftHandle plan; size_t workBytes = 0;
cufftCreate(&plan);
cufftSetAutoAllocation(plan, 0); // 1. 禁止内部隐式 cudaMalloc
int n[] = { 1024 };
cufftMakePlanMany(plan, 1, n, nullptr, 1, 1024, nullptr, 1, 1024,
                  CUFFT_C2C, 4096, &workBytes);
cufftSetWorkArea(plan, pool.alloc(workBytes)); // 2. 多串行 Plan 可共享最大 WorkArea
cufftSetStream(plan, stream);                  // 3. 绑定非默认流
```

---

## 4. `cufftPlanMany` 跨步批处理与 R2C/C2R 半频谱布局

`cufftPlanMany` 按公式 $\text{idx}(b, x) = b \cdot \text{idist} + x \cdot \text{istride}$ 支持连续行（`istride=1, idist=N`）、跨步列（`istride=Batch, idist=1`）或带对齐 Pitch 的批量变换，免去前置转置。

实数信号频谱共轭对称，`CUFFT_R2C` 仅输出 $\lfloor N/2 \rfloor + 1$ 个复数（即 $2(\lfloor N/2 \rfloor + 1)$ 个实数），带宽近乎减半，但 **In-Place 存在经典越界陷阱**：

```
例：N = 8 实数做 R2C In-Place：
逻辑输入 (8 floats):  [ r0 r1 r2 r3 r4 r5 r6 r7 ]
输出复数 (5 complex = 10 floats): [ X0 X1 X2 X3 X4 ] <-- 尾部多出 2 个 float!
必须预留 Padding：idist = 2 * (N/2 + 1) = 10 floats，odist = N/2 + 1 = 5 complex
```

| 模式 | `idist` | `odist` | 易错注意 |
|---|---|---|---|
| R2C Out-of-Place | $N$ (`float`) | $\lfloor N/2 \rfloor + 1$ (`cufftComplex`) | 无需输入 Padding |
| R2C In-Place | $2(\lfloor N/2 \rfloor + 1)$ (`float`) | $\lfloor N/2 \rfloor + 1$ (`cufftComplex`) | 2D/3D 仅对**最内维**填充 |
| **C2R（含异地）** | $\lfloor N/2 \rfloor + 1$ (`cufftComplex`) | $N$ (`float`) | **默认会原地覆写输入频谱！** 复用需先备份 |

---

## 5. Profiling 指标、工程坑与面试追问

- **Profiling 诊断**：单趟融合 C2C 理论流量为 `2 * N * 8B`。若 NCU `dram__bytes` 达 2~3 倍，说明触发多趟分解或 Bluestein。频域滤波场景可用 **cuFFT Callback（`cufftXtSetCallback`）** 把频域点乘与 `1/N` 归一化融合进 FFT 读写尾部。
- **高频坑**：① C2R 静默破坏输入频谱；② 忘调 `cufftSetStream` 退回 0 流导致多流串行；③ 2D/3D `n[]` 传反（cuFFT 按 Row-Major 传 `{H, W}`，Padding 在 `W` 维）。

### 面试深挖 Q&A
- **Q1：为何 `N=256, batch=8192` 的有效带宽常高于单条 `N=2M, batch=1`？**
  A：`N=256` 完全在片内单趟完成（1 读 1 写）；`N=2M` 需多趟全局转置，全局内存流量翻 2~3 倍。
- **Q2：实信号用 `R2C` 比虚部补 0 用 `C2C` 快多少？底层原理？**
  A：快 1.6x~1.9x。底层把偶/奇项打包成 $N/2$ 点复数序列做半长 C2C FFT，再经一次 $O(N)$ 蝶形拆出前半频谱。
- **Q3：如何消除 `FFT → 频域滤波 → IFFT` 的显存瓶颈？**
  A：把 `1/N` 吸收进频域滤波器系数省去独立缩放；用 `cufftPlanMany` 批量化；进阶用 `cufftXtSetCallback` 融合点乘，全流程砍掉 2 趟全局读写。

---

**关联学习**：[Day 10 CUDA Streams](../day10_streams/README.md) · [Day 34 显存池](../day34_memory_pool/README.md) · [Day 35 Nsight 剖析](../day35_nsight_profiling/README.md)
