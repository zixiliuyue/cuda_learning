# CUDA 核心专题：寄存器分配粒度、溢出剖析与 Occupancy 深度权衡

> **本篇定位**：[Day 08 README](./README.md) 介绍了占用率（Occupancy）的基本定义、`__launch_bounds__` 基础语法以及三个对照实验；本专题直击底层硬件规则——**为什么 README 中的粗略公式经常算错 Occupancy**（256 寄存器分配粒度与“悬崖效应”）、寄存器溢出到 Local Memory 的真实代价与检测手段，以及 GPU 优化史上最经典的 **Vasily Volkov 定律：为什么低 Occupancy + 高 ILP 往往碾压 100% Occupancy**。  
> **关联阅读**：[Day 08 README](./README.md) · [Day 06 GEMM 寄存器分块](../day06_tiled_matmul/CUDA-专题-GEMM性能优化七重境界.md) · [Day 07 缓存行与扇区](../day07_coalesced_access/CUDA-进阶专题-L1-L2缓存行与32B扇区访存剖析.md) · [Day 35 Nsight 剖析](../day35_nsight_profiling/README.md)

---

## 一、SM 寄存器文件硬件架构与 256-Register 分配粒度

在现代 NVIDIA GPU（Ampere / Ada / Hopper / Blackwell）中，每个 SM 拥有总量固定为 **65,536 个 32-bit 寄存器（256 KB）**，但它们并非一整块自由切分的池子，而是物理均分给 **4 个 Sub-Partition（Warp Scheduler）**，每个分区独占 **16,384 个寄存器**：

```text
                SM 寄存器文件 = 65,536 × 32-bit (256 KB)
┌─────────────────┬─────────────────┬─────────────────┬─────────────────┐
│ Sub-Partition 0 │ Sub-Partition 1 │ Sub-Partition 2 │ Sub-Partition 3 │
│  16,384 regs    │  16,384 regs    │  16,384 regs    │  16,384 regs    │
│ (Warp Sched 0)  │ (Warp Sched 1)  │ (Warp Sched 2)  │ (Warp Sched 3)  │
└─────────────────┴─────────────────┴─────────────────┴─────────────────┘
         │
         ▼  硬件分配单位 = 按 Warp 分配，且必须向上对齐到 256 寄存器的整数倍！
```

### 1.1 精确计算公式（纠正粗略除法）

[Day 08 README](./README.md) 中的 `regsPerSM / (numRegs * blockSize)` 忽略了硬件的**分配粒度（Allocation Granularity）**。实际上，SM 总是以 **256 个寄存器** 为最小分配块给每个 Warp 划拨寄存器（即每线程等效向上对齐到 **8 的倍数**：$256 / 32 = 8$）：

$$\text{RegsPerWarp} = \left\lceil \frac{\text{numRegs} \times 32}{256} \right\rceil \times 256 = \left\lceil \frac{\text{numRegs}}{8} \right\rceil \times 256$$

以每 SM 最大 48 Warps（如 Ada `sm_89` / Blackwell 消费级 `sm_120`，1536 线程/SM）与 64 Warps（如 Ampere `sm_80` / Hopper `sm_90`，2048 线程/SM）为例，驻留 Warp 上限呈剧烈的**阶梯状悬崖（Cliff Effect）**：

| 编译器报告 `numRegs` / 线程 | 实际对齐后 / 线程 | 每 Warp 占用寄存器 | 每 Sub-Partition 可驻 Warp (`floor(16384 / RegsPerWarp)`) | 每 SM 总活跃 Warp (4 分区) | 理论 Occupancy (以 64 Warp SM 计) | 理论 Occupancy (以 48 Warp SM 计) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 ~ 32** | 32 | 1,024 | 16 | 64 (受限于 MaxWarps) | **100%** (64/64) | **100%** (48/48) |
| **33 ~ 40** | **40** | **1,280** | **12** | **48** | **75%** (48/64) | **100%** (48/48) |
| **41 ~ 48** | 48 | 1,536 | 10 | 40 | **62.5%** (40/64) | **83.3%** (40/48) |
| **49 ~ 56** | 56 | 1,792 | 9 | 36 | **56.3%** (36/64) | **75.0%** (36/48) |
| **57 ~ 64** | 64 | 2,048 | 8 | 32 | **50.0%** (32/64) | **66.7%** (32/48) |
| **65 ~ 72** | **72** | **2,304** | **7** | **28** | **43.8%** (28/64) | **58.3%** (28/48) |
| **97 ~ 128** | 128 | 4,096 | 4 | 16 | **25.0%** (16/64) | **33.3%** (16/48) |
| **129 ~ 255** | 256 | 8,192 | 2 | 8 | **12.5%** (8/64) | **16.7%** (8/48) |

> **悬崖效应警示**：在 64-Warp SM（如 H100）上，每线程使用 **32** 个寄存器是 **100% Occupancy**；只要代码里多了一个活跃临时变量变成 **33** 个寄存器，硬件直接按 40 分配，**1 个寄存器直接砸掉 25% 的 Occupancy（64→48 Warps）**！此外，单线程硬件硬上限是 **255 个寄存器**，绝不可能超过。

### 1.2 四维短板原则（决定实际活跃 Block 数）

一个 SM 最终能同时驻留多少个 Block，取以下 **4 个硬件约束的最小值**（工程中应直接调用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor`，切忌手算拍脑袋）：

$$\text{ActiveBlocks/SM} = \min\Big(\text{MaxBlocks/SM},\;\; \left\lfloor\frac{\text{MaxWarps/SM}}{\text{Warps/Block}}\right\rfloor,\;\; \text{BlocksByRegs},\;\; \left\lfloor\frac{\text{SMEM/SM}}{\text{SMEM/Block}}\right\rfloor\Big)$$

---

## 二、寄存器溢出（Register Spilling）与 Local Memory 真相

当 Kernel 的活跃变量需求超过每线程硬件上限（255）或人为设定的寄存器上限（`__launch_bounds__` / `-maxrregcount`）时，编译器会把放不下的变量“驱逐”到 **Local Memory（本地内存，简称 LMEM）**。

### 2.1 揭秘 Local Memory 的物理本质

- **物理位置**：Local Memory **不在 SM 片上**，它本质上是驱动在**全局显存（Global DRAM）**中为每个线程划拨的一段私有区域（会经过 L1 和 L2 缓存）。
- **合并布局**：好消息是驱动将不同线程的 LMEM 栈帧按 4B/16B 交错排布（Thread-Interleaved），因此同一 Warp 发生 Spill 时，生成的 `STL`（Store Local）和 `LDL`（Load Local）指令通常是合并访问的。
- **真正致命的代价**：
  1. 额外的 `STL` / `LDL` 指令直接塞满 LSU 访存管线；
  2. 溢出数据狂刷 **L1 缓存**，把原本用于全局数据复用的热缓存行全部顶掉，导致缓存未命中雪崩；
  3. 一旦溢出量超出 L1 容量，直接退化为 **300~800 周期的片外显存访问**，性能断崖式暴跌。

### 2.2 触发 Local Memory 的两大元凶

1. **寄存器压力过大或强行压低上限**：比如 GEMM 的 `accum[16][16]` 占了 256 个浮点数，直接突破 255 上限；或用 `__launch_bounds__` 强压寄存器数。
2. **局部数组动态下标索引（最隐蔽的坑！）**：GPU 物理寄存器文件**不支持间接/动态寻址**！如果代码写了：
   ```cpp
   float buf[8];
   buf[threadIdx.x % 8] = val; // ❌ 下标在编译期未知 -> 编译器被迫把整个 buf[8] 放进 Local Memory！
   ```
   **修复法则**：凡是线程私有数组，访问循环必须加 `#pragma unroll` 且保证所有下标均为**编译期常量**，否则编译器无法将其标量替换（SROA）进物理寄存器！

### 2.3 编译期与运行期精确抓捕 Spill

**第一步（编译期零成本检查）**：给 `nvcc` 加上 `-Xptxas -v`（或在 CMake 中添加 `--ptxas-options=-v`）：

```text
ptxas info    : Compiling entry function '_Z14heavy_kernelPf' for 'sm_120'
ptxas info    : Function properties for _Z14heavy_kernelPf
    48 bytes stack frame, 32 bytes spill stores, 36 bytes spill loads   <-- 🚨 警报！发生溢出！
ptxas info    : Used 64 registers, 368 bytes cmem[0]
```

- 只要看到 `spill stores > 0` 或 `spill loads > 0`，立刻警惕！
- **第二步（运行期确认伤害程度）**：并非所有 Spill 都是灾难（少量一次性 Spill 若 100% 命中 L1 且位于冷路径影响不大）。用 `ncu` 核查真实 LMEM 流量：
  ```bash
  ncu --metrics l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum ./app
  ```

---

## 三、`__launch_bounds__` 与 `-maxrregcount` 精准控压

| 控制手段 | 作用粒度 | 行为特征 | 推荐使用场景 |
| :--- | :--- | :--- | :--- |
| `__launch_bounds__(maxTPB, minBPM, maxBPC)` | **单个 Kernel** | 告诉编译器本 Kernel 最多用 `maxTPB` 线程/Block，且希望每 SM 至少驻留 `minBPM` 个 Block；CUDA 12+ 新增第 3 参数 `maxBlocksPerCluster`（Hopper/Blackwell 集群约束） | **首选！** 精准控制单个热点 Kernel，不误伤其他 Kernel |
| `-maxrregcount=N` | **整个编译单元 (`.cu`)** | 全局一刀切限制所有 Kernel 最多 N 个寄存器 | 仅用于快速实验摸底，慎用于生产多 Kernel 文件 |

> **踩坑提醒**：用 `__launch_bounds__(256, 4)` 编译的 Kernel，如果运行时你以 `<<<grid, 512>>>`（超过 `maxTPB=256`）启动，CUDA 会直接报错 **`cudaErrorLaunchOutOfResources (701)`**！

---

## 四、Vasily Volkov 经典洞见：为什么低 Occupancy + 高 ILP 能击败 100% Occupancy？

初学者最大的思维误区是把 **“100% Occupancy” 等同于 “最高性能”**。UC Berkeley 学者 **Vasily Volkov** 在其传奇论文 *"Better Performance at Lower Occupancy"* 中用数学与实测彻底颠覆了这一教条。

### 4.1 GPU 上的利特尔法则（Little's Law）

想把一条延迟为 $L$ 周期、吞吐为 $T$ 操作/周期的硬件流水线（无论是 FMA 算术管线还是 DRAM 显存总线）彻底打满，系统内必须同时存在足够多的**在途独立操作数（In-Flight Operations）**：

$$\text{所需并发操作数} = \text{Latency } (L) \times \text{Throughput } (T)$$

而 GPU 提供这些并发操作，有**两条完全正交的途径**：

$$\text{总并发度} = \underbrace{\text{TLP（线程级并行 / Occupancy）}}_{\text{靠更多活跃 Warp 轮流发射}} \times \underbrace{\text{ILP（指令级并行）}}_{\text{靠单个线程内部发射多条无依赖指令}}$$

### 4.2 算一笔震撼的数值账

假设一个 SM 子分区的 FMA 管线延迟 $L = 4$ 周期、每周期吞吐 1 条 Warp 指令（$T = 1$）；而显存访存延迟 $L_{\text{mem}} = 400$ 周期：

- **方案 A（高 Occupancy=100%，ILP=1）**：每 SM 驻留 16 个 Warp/分区，每个线程只算 1 个数据，寄存器吃紧（仅 32 regs/线程），无法做寄存器分块与预取，每个元素都得重复查 Shared/Global Memory。
- **方案 B（低 Occupancy=25%，ILP=4~8）**：每 SM 仅驻留 4 个 Warp/分区，但每个线程分到 **128 个寄存器**！每个线程同时持有 4~8 个互相独立的累加器或预取寄存器：

```text
【ILP = 1（串行依赖链，必须靠海量 Warp 切来切去掩盖延迟）】
  Cycle:   1       2       3       4       5       6       7       8
  Warp 0: [FFMA r0]──等待 4 周期数据依赖──►[FFMA r0]──等待 4 周期──►
           ▲ 期间必须切换 Warp 1, Warp 2, Warp 3 填坑

【ILP = 4（单线程 4 路独立指令，单 Warp 自己就能打满 FMA 管线！）】
  Cycle:   1       2       3       4       5       6       7       8
  Warp 0: [FFMA r0][FFMA r1][FFMA r2][FFMA r3][FFMA r0][FFMA r1][FFMA r2][FFMA r3]
           └───────── 零气泡满载！此时仅需极低 Occupancy 即可 100% 吃满算力 ─────────┘
```

### 4.3 代码级对照：从低 ILP 到 4 路 ILP 展开

```cpp
// ❌ ILP = 1：每次迭代依赖上一次 acc，单个 Warp 最多只能发挥 25% 算术管线吞吐
float acc = 0.0f;
for (int i = 0; i < N; ++i) {
    acc = fmaf(a[i], b[i], acc);
}

// ✅ ILP = 4：4 条完全独立的依赖链，同时提升寄存器利用率，在 25%~50% Occupancy 下轻松打满流水线
float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
for (int i = 0; i < N; i += 4) {
    acc0 = fmaf(a[i + 0], b[i + 0], acc0);
    acc1 = fmaf(a[i + 1], b[i + 1], acc1);
    acc2 = fmaf(a[i + 2], b[i + 2], acc2);
    acc3 = fmaf(a[i + 3], b[i + 3], acc3);
}
float acc = (acc0 + acc1) + (acc2 + acc3);
```

这正是 **[Day 06 GEMM 2D 寄存器分块](../day06_tiled_matmul/CUDA-专题-GEMM性能优化七重境界.md)** 的底层哲学：cuBLAS 的顶尖 SGEMM Kernel 的理论 Occupancy 往往只有 **25% ~ 37.5%**，却跑出了 95%+ 的峰值算力——因为它用更少的活跃 Warp 换取了每线程 128 个寄存器，同时收获了 **64 路超高 ILP** 和 **Shared Memory 流量暴降 8 倍** 的双重红利！

---

## 五、`ncu` Warp Stall 原因诊断与工程决策树

别盲目追求 Occupancy，打开 `ncu --set full` 查看 **Warp State Statistics（Stall Reasons）** 再动手：

| 主导 Stall 原因 | 硬件含义 | 是否该提高 Occupancy？ | 正确优化策略 |
| :--- | :--- | :---: | :--- |
| **`Stall Long Scoreboard`** | 等待 Global/Local Memory 访存返回 | **是（前提是不引发 Spill）** | 提高 Occupancy 增加 TLP，**或**保持低 Occupancy 但用双缓冲 / `float4` / 预取增加在途请求数 |
| **`Stall Math Pipe Throttle`** | 算术流水线已经排满 | **否！** | 说明已经 Compute-Bound，提高 Occupancy 毫无收益；转向 Tensor Core 或算法降复杂度 |
| **`Stall Short Scoreboard`** | 等待 Shared Memory (`LDS`) 或特殊指令 | **视情况** | 减少 `LDS` 频率（2D 寄存器分块）或消除 Bank Conflict |
| **`Stall Wait` / `Execution Dependency`** | 指令间数据依赖未解开（ILP 不足） | 提高 Occupancy **或** 提高 ILP | 展开循环构造多路独立累加器（提高 ILP）往往比堆 Occupancy 更有效 |
| **`Stall Barrier`** | 卡在 `__syncthreads()` 等同 Block 其他 Warp | 适度减小 Block Size | 如将 1024 线程/Block 拆为 256 线程/Block，让多个小 Block 互不阻塞、错峰同步 |
| **`Stall Not Selected`** | Warp 已就绪，只是调度器忙着服务别人 | **绝不需要！** | 恭喜，SM 调度器已被喂饱，当前 Occupancy 已经完全够用 |
