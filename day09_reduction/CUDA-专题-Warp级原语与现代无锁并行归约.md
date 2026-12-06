# CUDA 核心专题：Warp 级原语、独立线程调度与现代无锁并行归约

> **本篇定位**：[Day 09 README](./README.md) 已经完成了原子加、共享内存树形归约和基础 `__shfl_down_sync` 的入门对比；本专题深入 Volta+（`sm_70+`）**独立线程调度（ITS）下的 `mask` 语义与死锁陷阱**、Warp Shuffle / Vote / Match 原语全家桶、Mark Harris 经典的 **7 步归约演进路线到现代 `float4` SOTA 归约**，以及 **Cooperative Groups `cg::reduce`**（Ampere+ `redux.sync` 硬件加速）工程实战。  
> **关联阅读**：[Day 09 README](./README.md) · [Day 04 共享内存与 Bank Conflict](../day04_matrix_transpose/CUDA-专题1-共享内存与银行冲突（Bank%20Conflict）.md) · [Day 07 向量化与合并访存](../day07_coalesced_access/CUDA-进阶专题-L1-L2缓存行与32B扇区访存剖析.md) · [Day 17 前缀和 Scan](../day17_scan/README.md) · [Day 39 NCCL AllReduce](../day39_nccl_allreduce/README.md)

---

## 一、独立线程调度（ITS）与 `*_sync` 掩码语义：千万别踩的死锁雷区

在 Volta（`sm_70`）之前的架构中，一个 Warp 的 32 个线程共用同一个程序计数器（PC），分支发散后必然隐式锁步重汇聚（Lockstep），因此老代码常常依赖“隐式 Warp 同步”甚至省去同步语句。

**从 Volta (`sm_70`) 到 Blackwell (`sm_120`)，GPU 引入了独立线程调度（Independent Thread Scheduling, ITS）**：

```text
【Pascal 及以前：共享单个 PC（隐式锁步）】
  Warp PC ──► 全 32 线程强制沿同一分支栈执行，分支结束自动重汇聚

【Volta+ (sm_70+)：每线程独立 PC + 独立调用栈】
  Lane 0..15  PC_A ──► 执行 if 分支 ──► 可能先冲到下游代码！
  Lane 16..31 PC_B ──► 执行 else 分支 ──► 稍后才到达下游！
                                         ▲ 若此时不显式同步，读共享内存或做 Shuffle 会发生竞态或死锁！
```

### 三条必须刻在脑子里的 `mask` 铁律

1. **契约含义**：`__shfl_down_sync(mask, val, delta)` 中的 32 位 `mask` 是一份**硬件同步契约**——所有在 `mask` 中对应 bit 为 `1` 的线程**必须**全部执行到同一条动态指令；只要有一个位为 `1` 的线程因 `if/return` 提前退出，硬件收敛栅栏将**永久死锁（Hang）**或触发未定义行为！
2. **慎用 `__activemask()` 陷阱**：
   ```cpp
   // ❌ 经典错误：在分支内部调用 __activemask() 以为能抓到所有活着的线程
   if (tid < N) {
       unsigned mask = __activemask(); // ITS 下，哪怕都满足 tid<N，线程也可能在不同周期到达，mask 不完整！
       val += __shfl_down_sync(mask, val, 16); // 结果随机错误！
   }
   // ✅ 正确姿势：在分支发散前保证全 Warp 存活（越界线程补 0），固定传 0xFFFFFFFF；
   //   或者显式用 __ballot_sync(0xFFFFFFFF, cond) 在全 Warp 层先算出精确收敛掩码！
   ```
3. **何时必须调用 `__syncwarp(mask)`**：
   - 当同一个 Warp 内线程**通过 Shared Memory 交换数据**（而非走 `*_sync` Shuffle）时，必须插入 `__syncwarp()` 作为内存栅栏与重汇聚点；老教程里的 `volatile __shared__` 写法在 Volta+ 上**已经正式失效（UB）**！

---

## 二、Warp 级原语全家桶速查（Shuffle / Vote / Match）

Warp 原语直接在寄存器之间走片上 Crossbar 交换数据（延迟仅 ~2~4 周期，零 Shared Memory 占用，零 Bank Conflict）：

| 类别 | 核心原语函数 | 硬件行为与数据流向 | 典型算法应用 |
| :--- | :--- | :--- | :--- |
| **Shuffle** | `__shfl_sync(mask, v, srcLane)` | 从 `srcLane` 广播 `v` 给全 Warp | Warp 内共享标量、广播主元/阈值 |
| **Shuffle** | `__shfl_down_sync(mask, v, delta)` | `lane` 读取 `lane + delta` 的值 | **并行归约（Sum / Max / Min）**，结果落在 Lane 0 |
| **Shuffle** | `__shfl_up_sync(mask, v, delta)` | `lane` 读取 `lane - delta` 的值 | **Warp 级前缀和（Scan / Inclusive Sum）**（见 [Day 17](../day17_scan/README.md)） |
| **Shuffle** | `__shfl_xor_sync(mask, v, laneMask)` | `lane` 与 `lane ^ laneMask` 蝶形交换 | **Butterfly All-Reduce**（5 步后 **32 个线程全部拿到最终和**，无需再广播！） |
| **Vote** | `__ballot_sync(mask, pred)` | 将 32 个布尔值打包成 1 个 32-bit 掩码 | 配合 `__popc()` 做 **Warp 级流压缩（Stream Compaction）** 与聚合原子加 |
| **Vote** | `__any_sync` / `__all_sync` | 全 Warp 逻辑或 / 逻辑与 | 早停判定（如 Iterative Solver 收敛检测、跳过全零稀疏块） |
| **Match** | `__match_any_sync(mask, val)` | 返回与当前线程 `val` 相等的所有 Lane 掩码 | 稀疏直方图 / Embedding 梯度按相同 Index 分组聚合（Volta+） |

### 杀手级技巧：Warp-Aggregated Atomics（聚合原子加）

当多个线程可能同时向同一个全局计数器执行 `atomicAdd(counter, 1)`（例如目标检测 NMS、图遍历 BFS 写前沿队列）时，用 `__ballot_sync` + `__popc` 可将冲突骤降 **32 倍**：

```cpp
__device__ int atomicAggInc(int* counter) {
    unsigned active = __activemask();              // 此处仅在已知分支内统计实际活跃线程
    int leader = __ffs(active) - 1;                // 选出编号最小的活跃 Lane 作为代表
    int lane_id = threadIdx.x & 31;
    int rank = __popc(active & ((1u << lane_id) - 1)); // 计算本线程在活跃集合中的偏移序号
    int base = 0;
    if (lane_id == leader) {
        base = atomicAdd(counter, __popc(active)); // 整个 Warp 只发 1 次全局 atomicAdd！
    }
    base = __shfl_sync(active, base, leader);      // 代表把拿到的起始偏移广播给同组所有线程
    return base + rank;
}
```

---

## 三、从 Mark Harris 七步法到现代 SOTA 归约演进

归约（Reduction）的算术强度极低（每个 `float` 读 4B 仅做 1 次加法，$I = 0.25\text{ FLOP/B}$），它是**纯粹的显存带宽标尺算子**——衡量归约写得好不好，唯一标准就是看**有效带宽能否逼近硬件峰值显存带宽的 85%~90%**（详见 [Day 05 算账](../day05_device_query/CUDA-进阶专题-GPU硬件参数与理论性能算账.md)）。

| 演进阶段 | 核心改动 | 解决的瓶颈 | 现代工程评价 |
| :--- | :--- | :--- | :--- |
| **Step 1** | 交错寻址 + `%` 取模判断 | 入门树形归约 | ❌ 严重 Warp 分支发散 + 昂贵整数取模 |
| **Step 2** | 跨步索引 `index = 2 * s * tid` | 消除分支发散 | ❌ 引入严重 Shared Memory Bank Conflict |
| **Step 3** | 顺序寻址 `sdata[tid] += sdata[tid + s]` | 消除 Bank Conflict | 🟡 仍有一半线程首轮空转 |
| **Step 4** | **首次从 Global 加载即累加 2 元素** | 砍掉一半空闲线程，吞吐翻倍 | 🟢 重要里程碑 |
| **Step 5** | 展开最后 32 线程（历史 `volatile` 写法） | 省去最后 5 轮 `__syncthreads()` | ⚠️ **历史写法在 Volta+ 已过时！** 必须改用 Shuffle |
| **Step 6** | 模板参数完全展开 `blockSize` | 消除循环控制指令与分支 | 🟢 编译器常量折叠 |
| **Step 7 (现代 SOTA)** | **Grid-Stride Loop + `float4` 向量化加载 + 两级 Warp Shuffle + 单 Pass 原子收尾** | 128-bit 满带宽读入 + 极少 Block 同步 + 零二阶段启动开销 | ✅ **工业界生产级范式** |

### 现代 SOTA 单 Pass 向量化归约完整实现

```cpp
#include <cuda_runtime.h>

__device__ __forceinline__ float warpReduceSum(float val) {
    // Butterfly XOR 或 Down Shuffle 均可；若后续全 Warp 都需要结果（如 Softmax/LayerNorm），改用 __shfl_xor_sync
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

template <int BLOCK_SIZE = 256>
__global__ void reduce_sota_vec4_kernel(const float* __restrict__ in,
                                        float* __restrict__ out,
                                        size_t n) {
    static_assert(BLOCK_SIZE <= 1024 && BLOCK_SIZE % 32 == 0, "BLOCK_SIZE must be multiple of 32");
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;

    // 1. Grid-Stride Loop + float4 向量化：极大提升每线程工作量与 LDG.128 带宽利用率
    float sum = 0.0f;
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t n_vec = n / 4;

    const float4* in_vec = reinterpret_cast<const float4*>(in);
    for (size_t i = tid; i < n_vec; i += stride) {
        float4 v = in_vec[i]; // 单条 LDG.128 读取 16 字节，纯寄存器累加，零同步！
        sum += (v.x + v.y) + (v.z + v.w);
    }
    // 处理尾部不足 4 个元素的零头（仅首个 Grid 尾部极少数线程进入）
    for (size_t i = n_vec * 4 + tid; i < n; i += stride) {
        sum += in[i];
    }

    // 2. 第一级：Warp 内无锁寄存器归约（32 -> 1）
    sum = warpReduceSum(sum);

    // 3. 跨 Warp 汇总：仅需极小共享内存（32 个 float = 128B！）
    __shared__ float warp_sums[NUM_WARPS];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();

    // 4. 第二级：仅 Warp 0 汇总所有 Warp 部分和，并用单次 atomicAdd 省去第二轮 Kernel 启动
    if (wid == 0) {
        sum = (lane < NUM_WARPS) ? warp_sums[lane] : 0.0f;
        sum = warpReduceSum(sum);
        if (lane == 0) {
            atomicAdd(out, sum); // Grid 规模通常仅 2~4 × SM 数（几百次原子加，开销可忽略！）
        }
    }
}
```

> **为什么这里可以用 `atomicAdd` 而不慢？** [Day 09 README](./README.md) 中慢是因为 **400 万个线程** 争抢同一个地址；而在 Grid-Stride SOTA 版本中，我们只启动 `gridDim = 4 * numSMs`（如 RTX 5060 Ti 上仅 144 个 Block），全 GPU 总共只发生 **144 次** `atomicAdd`，耗时不到 1 微秒，直接省掉了第二阶段 Kernel 启动与中间缓冲区 `d_block_sums`！

---

## 四、现代 C++ 抽象：Cooperative Groups `cg::reduce` 与硬件 `redux.sync`

从 CUDA 11+ 起，NVIDIA 推荐在工程中使用 `<cooperative_groups/reduce.h>` 替代手写内联循环：

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__device__ float warp_sum_cg(float val) {
    auto tile32 = cg::tiled_partition<32>(cg::this_thread_block());
    return cg::reduce(tile32, val, cg::plus<float>());
}

__device__ int warp_sum_int_hw(int val) {
    auto tile32 = cg::tiled_partition<32>(cg::this_thread_block());
    // 在 Ampere (sm_80+) 上，对 int/unsigned 的 plus/min/max/bit_and 等操作，
    // 编译器会自动降级为单条硬件指令 redux.sync.add.s32（仅 1 条指令代替 5 轮 Shuffle！）
    return cg::reduce(tile32, val, cg::plus<int>());
}
```

- **可读性与安全性**：自动推导精确的线程组掩码，支持任意 2 的幂次子分区（如 `tiled_partition<16>`、`tiled_partition<8>`，在 Transformer LayerNorm / RMSNorm / Softmax 的小隐藏维度中极其好用）。
- **硬件指令红利**：在 `sm_80+` 上，整数类型的 `cg::reduce` 直接编译为单周期级硬件加速指令 `REDUX.SYNC`，省去 5 轮指令与额外寄存器。

---

## 五、同步排错与性能验收工具链

1. **抓捕隐藏的 Warp 掩码/同步 Bug（必跑！）**：
   ```bash
   # 检测非法的 __syncwarp / __shfl_*_sync 掩码不匹配、分支发散死锁与未同步共享内存访问
   compute-sanitizer --tool synccheck ./reduction
   compute-sanitizer --tool racecheck ./reduction
   ```
2. **用 `ncu` 校验带宽饱和度与 Warp 执行效率**：
   ```bash
   ncu --metrics \
     gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
     smsp__thread_inst_executed_per_inst_executed.ratio \
     ./reduction
   ```
   - `dram_throughput` 应达到 **80% ~ 90%+**（若低于 50%，检查是否漏了 `float4` 或 Grid-Stride 过小导致 Tail Effect）；
   - `thread_inst_executed_per_inst_executed.ratio`（平均活跃线程数，满分 32）越接近 32 说明分支发散越少。
