# CUDA 进阶专题：GPU 并行排序体系与 Radix Sort 底层剖析

> **前置基础**：全局内存多轮 Bitonic Sort 与 `tid ^ j` 配对逻辑见 [./README.md](./README.md)。本文梳理 GPU 排序选型体系：如何用 `__shfl_xor_sync` 将 Bitonic 压进寄存器，以及大数组王者 **CUB `DeviceRadixSort`（含 Onesweep）** 的底层实现。

---

## 1. GPU 并行排序算法谱系

[./README.md](./README.md) 对 $2^{20}$ 元素启动 210 轮全局 Kernel（$420N$ 显存读写）。工业级按 **规模 + Key 类型** 分层选型：

| 算法 | 复杂度 | 最佳规模 | 核心定位与优势 |
|---|---|---|---|
| **Warp Bitonic Sort** | $O(N\log^2 N)$ | $N \le 32$ | 零共享内存、15 条 `__shfl_xor_sync` 寄存器全排序，Top-K 基元 |
| **Shared Bitonic / Merge** | $O(N\log^2 N)$ | $N \le 4096$ | 单 Kernel 片内完结，将大数组 Bitonic 的 `j < BLOCK_SIZE` 轮次全融合 |
| **Radix Sort (CUB)** | **$O(kN)$** | **$N \ge 10^4\sim 10^9$** | **大数组绝对王者**（整数/浮点），带宽受限，RTX 4090 可达 >10 Gkeys/s |
| **Merge Path Sort** | $O(N\log N)$ | $N \ge 10^4$ | 支持任意自定义 Comparator，二分对角线解决归并负载均衡 |

---

## 2. Warp-Level Bitonic Sort（`__shfl_xor_sync` 零同步）

```
Lane 0..7:  k=2,j=1: (0^1)(2^3)(4^5)(6^7) -> k=4,j=2: (0^2)(1^3)... -> 共 15 条 SHFL 完结 32 元素！
```

```cpp
__device__ __forceinline__ float warp_bitonic_sort_asc(float val) {
    unsigned mask = 0xffffffffu;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        bool dir = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            float partner = __shfl_xor_sync(mask, val, j);
            bool take_min = ((lane & j) == 0) ? dir : !dir;
            val = take_min ? fminf(val, partner) : fmaxf(val, partner);
        }
    }
    return val;
}
```

---

## 3. CUB `DeviceRadixSort` 与 Onesweep 底层剖析

LSD 基数排序每次处理 $b=8$ 位（256 桶），32-bit Key 仅需 **4 趟**稳定排序：

```
【传统 3-Kernel Radix Pass（每 8-bit 需 2 读 1 写）】
  Upsweep(局部直方图) ─► Global Scan(桶全局偏移) ─► Downsweep(片内重排 + Scatter 写)

【CUB Onesweep（Merrill & Adinets 2022，每 8-bit 仅 1 读 1 写）】
  预扫 1 次全部 4 趟 256-bin 全局直方图 (1 读)
  每趟融合：局部计数 + Chained Scan (Decoupled Look-back，见 Day 17) + 片内聚合写
  ──► 32-bit 总流量仅 5 读 + 4 写 = 36 Bytes/Key！
```

- **为何 Scatter 前必须在 Shared Memory 局部重排？** 直接按 256 桶随机散射写全局内存会导致 32 线程命中 32 个缓存行（写放大 32x）；CUB 在 CTA 内先用 Warp Multi-Split（`__ballot_sync` 位掩码）将 Tile 按桶归并排齐，再一次性 **合并写回** 全局显存。
- **IEEE-754 浮点位翻转（Twiddle）**：正数仅翻符号位（`u ^ 0x80000000u`），负数翻全部 32 位（`~u`），零分支映射到无符号单调序，排完逆变换还原。

```cpp
#include <cub/cub.cuh>
cub::DoubleBuffer<uint32_t> d_keys(d_buf0, d_buf1);
size_t temp_bytes = 0;
// 若 Key 范围已知在 [0, 65536)，设 end_bit=16 直接砍半趟数提速 2x！
cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, d_keys, N, 0, 16, stream);
cub::DeviceRadixSort::SortKeys(d_temp,  temp_bytes, d_keys, N, 0, 16, stream);
uint32_t* result = d_keys.Current();
```

---

## 4. Profiling 指标、工程坑与面试追问

- **吞吐换算**：1000 GB/s 带宽卡在 Onesweep 36B/Key 下理论上限 ~27.7 Gkeys/s，实测 **10~15 Gkeys/s** 即属优秀。Value 为大结构体时务必改排 `(Key, 4B_Index)` 再单次 Gather。
- **高频坑**：① 忽略 `begin_bit/end_bit` 裁剪白跑高位零比特 Pass；② `thrust::sort` 默认隐式同步 `cudaMalloc` 阻塞多流（应换 CUB + 外部缓存池）；③ 含 `NaN` 会破坏 Bitonic 比较传递性导致乱序。

### 面试深挖 Q&A
- **Q1：为何 GPU 上 Radix Sort 全面碾压 QuickSort？**
  A：QuickSort 依赖动态 Pivot 与递归分区，引发严重分支发散、非合并访问与负载失衡；Radix Sort 控制流完全规则、零数据相关分支且可通过片内重排实现高度合并写。
- **Q2：基数位宽 $b$ 为何选 8-bit 而不是 4-bit 或 16-bit？**
  A：$b=4$ 趟数翻倍（8 趟）流量加倍；$b=16$ 需 65536 个桶（256 KB 直方图），远超单 SM Shared Memory 容量。$b=8$（256 桶 = 1 KB）是片内直方图与全局趟数的最佳平衡点。
- **Q3：LLM 采样（词表 $V=128000$ 取 Top-K）如何组合排序算法？**
  A：大词表用 **MSD Radix Select**（从高位逐 8-bit 筛出含 Top-K 的单桶，无需全排 128K）；对筛选出的极小候选集再用 Warp Bitonic Sort 片内精排。

---

**关联学习**：[Day 09 归约与 Warp Shuffle](../day09_reduction/README.md) · [Day 17 前缀和与 Decoupled Look-back](../day17_scan/README.md) · [Day 52 LLM Sampling](../day52_sampling/README.md)
