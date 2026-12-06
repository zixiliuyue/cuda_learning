# CUDA 进阶专题：前缀和演进与 Decoupled Look-back 单趟扫描

> **前置基础**：全局内存多轮 Blelloch Scan 上扫/下扫与置零机制见 [./README.md](./README.md)。本文深入三代 GPU Scan 演进：Kogge-Stone 与 Warp Shuffle、Blelloch 共享内存 Bank Conflict 消除，以及 CUB 单趟全局扫描的 **Decoupled Look-back** 原子状态机。

---

## 1. 块内扫描双雄：Kogge-Stone vs Blelloch

| 维度 | Kogge-Stone（步数高效） | Blelloch（工作高效） |
|---|---|---|
| 并行步数 / 总工作量 | $\log_2 n$ / $O(n \log_2 n)$ | $2\log_2 n$ / **$O(n)$** |
| 硬件映射甜点 | **Warp 级（$n=32$）**，`__shfl_up_sync` 仅 5 步零同步 | **Block 级（$n=512\sim 2048$）**，Shared Memory 省算力 |
| 访存隐患 | 读后写需双缓冲或同步 | 步长 $2^d$ 跨步极易触发 **32-way Bank Conflict** |

```cpp
// Warp 级 Kogge-Stone（零共享内存、零 __syncthreads）
__device__ __forceinline__ float warp_inclusive_scan(float val) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    return val;
}

// Block 级 Blelloch 消 Bank Conflict（每 32 槽插入 1 空槽，仅增 3.1% 共享内存）
#define CONFLICT_FREE_OFFSET(idx) ((idx) >> 5)
```

---

## 2. 全局多块扫描：3-Pass vs 单趟 Decoupled Look-back

传统 **3-Pass Reduce-then-Scan**（块内写回+块和 → 扫块和 → 重读加偏移）需要 **3 读 2 写（$5N$ 流量）**。Duane Merrill 提出 **Decoupled Look-back**（CUB `DeviceScan` 核心），将全局扫描压至理论极限 **1 读 1 写（$2N$ 流量，逼近 `memcpy` 带宽）**：

```
动态领取单调 Tile ID (atomicAdd 防调度死锁!)
   Tile 0        Tile 1        Tile 2        Tile 3
  [状态: P]     [状态: P]     [状态: A]     [状态: A] ← Tile 3 向左回看 (Look-back)
  Inc=10        Inc=25        Agg=8         Agg=12
                    ▲             ▲             │
                    └─────────────┴─────────────┘
   读 Tile 2 (A: 累加 8 继续左看) → 读 Tile 1 (P: 累加 25 立即停!)
   得独占前缀 33 → 原子发布自身 [P, Inc=45]，同时广播 33 给本块所有线程！
```

| 状态码 | 含义 | 存储值 | 回看线程行为 |
|---|---|---|---|
| `X` (Invalid) | 该 Tile 尚未算完块和 | 无效 | 自旋等待（绕过 L1 读） |
| `A` (Aggregate) | 局部块和就绪，全局前缀未定 | `agg` | 累加 `agg`，继续向 `id - 1` 回看 |
| `P` (Inclusive Prefix) | 全局包含前缀已确定 | `inc` | 累加 `inc` 并 **立即终止回看** |

```cpp
// 关键：1) 先用单 Warp 并行向前读 32 个相邻 Tile 状态（而非单线程串行查）
//      2) 写入 status/value 必须打包 64-bit 原子或加 __threadfence() 保证全局可见顺序
//      3) 轮询读取须用 atomic / acquire / ld.cg 绕过 L1 缓存，否则永久死锁！
```

---

## 3. Profiling 指标、工程坑与面试追问

- **Profiling 基准**：大数组单趟 Scan 理论流量 `2 * N * sizeof(T)`，CUB `DeviceScan` 通常跑出设备峰值带宽的 **80%~90%**。
- **高频工程坑**：
  1. **用 `blockIdx.x` 当 Tile ID 导致永久死锁**：CUDA 不保证低编号 Block 先驻留 SM！必须在 Kernel 开头通过 `atomicAdd(&tile_counter, 1)` 动态领取连续递增 ID，确保所有前驱 Tile 已在 SM 上运行。
  2. **未绕过 L1 缓存轮询**：普通指针读取 `tile_status[k]` 会命中只读 L1 缓存，永远看不到前驱写回的新状态。
  3. **浮点结合律误差**：并行树形累加与 CPU 串行累加在大 $N$ 下误差按 $\sqrt{N}$ 增长，高精度统计须用 `double` 累加。

### 面试深挖 Q&A
- **Q1：为何 Warp 内普遍用工作量更大的 Kogge-Stone（$O(N\log N)$）而非 Blelloch（$O(N)$）？**
  A：Warp 32 线程硬件锁步，Kogge-Stone 只需 5 步 `__shfl_up_sync`；Blelloch 需要 10 步且空闲 Lane 省不下硬件算力，反而步数翻倍导致延迟更高。
- **Q2：Decoupled Look-back 为何绝大多数时候只回看 1~2 步？**
  A：前驱 Tile 完成后立刻将状态升级为 `P`（包含前缀），后续 Tile 撞到最近一个 `P` 即刻截断回看链，延迟几乎完全隐藏在访存流水线中。
- **Q3：Stream Compaction（流压缩 / `copy_if`）如何基于 Scan 实现？**
  A：对谓词 `flag[i] ∈ {0,1}` 做 Exclusive Scan 得输出下标 `pos[i]`，满足条件者直接写 `out[pos[i]] = in[i]`；CUB `DeviceSelect::If` 直接将两者融进单趟 Look-back Kernel。

---

**关联学习**：[Day 09 并行归约](../day09_reduction/README.md) · [Day 16 Radix Sort](../day16_sort/README.md) · [Day 18 图计算 Frontier](../day18_graph_bfs/README.md)
