# CUDA 核心专题：多层级 Roofline 建模与 Nsight Warp Stall 诊断心法

> 本专题是 [Day 35 README](./README.md) 的性能工程方法论与微架构诊断核心指南。基础 `ncu`/`nsys` 命令行入门、四类教学 Kernel 及简单 Roofline 概念请直接参阅主教程；下文深入构建**多层级定量 Roofline 模型（HBM / L2 / SMEM × SIMT / Tensor Core）**，系统拆解 `nsys` 宏观时间线病症，并逐条解码 `ncu` 中 **Top 9 Warp Stall Reasons 的硬件微架构根因与精准代码级处方**。
>
> **关联天数**：[Day 08 占用率深度分析](../day08_occupancy/README.md) · [Day 20 综合性能调优](../day20_performance_tuning/README.md) · [Day 30 GPU 微架构演进](../day30_summary/CUDA-进阶专题-GPU微架构演进全景（Volta到Blackwell）.md) · [Day 79 训练性能剖析](../day79_train_profiling/README.md)

---

## 1. 超越单斜坡：多层级定量 Roofline 模型（Hierarchical Roofline）

入门教材常把 GPU 简化成“一条 HBM 带宽斜坡 + 一条 FP32 算力横线”。在现代 GPU（Ampere / Ada / Hopper / Blackwell）上，这种粗糙模型极易产生严重误判——**一个 Kernel 的 HBM 带宽利用率只有 15%、FP32 算力只有 10%，难道它“哪儿都没跑满”吗？未必！它很可能正狠狠撞在 L2 带宽屋顶、SMEM 带宽屋顶，或者 Tensor Core 算力屋顶上！**

### 1.1 现代 GPU 的多斜坡与多屋顶全景
以 **NVIDIA H100 SXM5** 为例，硬件内部存在多层截然不同的带宽斜坡与计算屋顶：

```text
性能 log(TFLOPS)
1000 ┤                                 ┌───────────────────────── FP16 Tensor Core (~989 TF)
     │                                /│   ▲ 拐点 AI_TC ≈ 295 FLOP/B (极难喂饱!)
 100 ┤                       ┌───────/─┼───────────────────────── FP32 SIMT (~67 TF)
     │                      /       /  │   ▲ 拐点 AI_FP32 ≈ 20 FLOP/B
  10 ┤          SMEM (~33 TB/s)    /   │
     │            /  L2 (~12 TB/s)/    │
   1 ┤           /    /  HBM3 (3.35 TB/s)
     └──────────┴────┴───────────┴─────┴────────────────────────► log(算术强度 FLOP/Byte)
               0.5   2          20    295
```

| 硬件层级 / 计算单元 | H100 SXM5 理论峰值 | A100 SXM4 理论峰值 | 相对 HBM 的算术强度拐点（以 H100 为例） |
| :--- | :---: | :---: | :--- |
| **HBM 显存带宽** | 3.35 TB/s | 2.04 TB/s | 基准斜坡（AI = FLOPs / HBM Bytes） |
| **L2 Cache 带宽** | ~12 TB/s | ~6.5 TB/s | 当数据全驻留 L2 时，带宽天花板抬升 **~3.6×** |
| **Shared Memory / L1 带宽** | ~33 TB/s（132 SM × 128B/clk） | ~19 TB/s | 带宽天花板抬升 **~10×**（前提：零 Bank Conflict） |
| **FP32 SIMT 峰值** | ~67 TFLOPS | 19.5 TFLOPS | **20.0 FLOP/Byte** |
| **FP16 Tensor Core 峰值** | ~989 TFLOPS | 312 TFLOPS | **295.2 FLOP/Byte**（普通 GEMM 需极大 Tile 才能触顶！） |
| **FP8 Tensor Core 峰值** | ~1979 TFLOPS | — | **590.7 FLOP/Byte** |

### 1.2 如何用多层级 Roofline 精准定位真实瓶颈？
在 `ncu` 的 **GPU Speed Of Light Throughput** + **Roofline Chart** 中，同一份 Kernel 会同时画出三个点：
- **$I_{\text{HBM}} = \frac{\text{FLOPs}}{\text{DRAM Bytes}}$**：位于最右侧（因经过 L1/L2 缓存过滤，DRAM 字节最小）。若该点紧贴 HBM 斜坡，说明是真 **DRAM-Bound**。
- **$I_{\text{L2}} = \frac{\text{FLOPs}}{\text{L2 Bytes}}$**：位于中间。若 HBM 利用率仅 20%，但 L2 点死死顶在 L2 斜坡上，说明问题出在 **L1 命中率过低或过度跨 Block 争抢 L2**（优化方向：加大 SMEM 分块缓存或引入 Hopper TMA Multicast / L2 持久化策略）。
- **$I_{\text{L1/SMEM}} = \frac{\text{FLOPs}}{\text{L1+SMEM Bytes}}$**：位于最左侧。若该点顶在 L1/SMEM 屋顶，说明**寄存器复用不足**（需引入 Register Blocking / Outer-Product 累加减少 SMEM 读取频次）或存在严重 **Shared Memory Bank Conflict**！

> **量化直觉（以矩阵乘 $M\times N\times K$ 为例）**：一个输出块大小为 $B_M \times B_N$ 的 Tiled GEMM，每轮 $K$ 步长 $B_K$ 的计算量为 $2 B_M B_N B_K$，读取 $A,B$ 字节（FP16）为 $2(B_M + B_N) B_K$，算术强度为：
> $$\text{AI} = \frac{B_M B_N}{B_M + B_N} \text{ FLOP/Byte}$$
> 代入 $B_M = B_N = 128$ 时，仅得 $64\text{ FLOP/B}$——在 A100（FP16 拐点 153）和 H100（拐点 295）上**依然不够触顶**！这就是为什么现代极速 GEMM 必须把 Tile 做大到 $128\times 256$ 并叠加 L2 Threadblock Swizzling（Rasterization 提高跨 Block 的 L2 命中率）！

---

## 2. 黄金诊断纪律：先 `nsys` 宏观排雷，再 `ncu` 微观开刀

新手最常犯的错就是上来直接对着某一个 Kernel 跑 `ncu` 扣寄存器——结果辛辛苦苦把一个占总时间 3% 的 Kernel 优化了 2 倍，端到端提速不到 1.5%。**标准性能工程必须严格遵循“Top-Down 两段式”**：

### 第一段：Nsight Systems (`nsys`) 抓出四大系统级气泡
在 `nsys-ui` 中打开时间线，对照以下四种最致命的“反模式”图形逐一清剿：

```text
[病症 1：CPU Launch Bound — 碎小 Kernel 瀑布]
CPU CUDA API: ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ (Python/C++ 拼命 Launch)
GPU Stream 0:  █   █   █   █   █   █   █   █  (全是白色缝隙! GPU 闲置 70%)
▶ 处方：算子融合 (Triton/手写 Fused Kernel) 或直接录制 CUDA Graph (Day 92)！

[病症 2：隐式同步断崖 — Pageable Copy / cudaFree / .item()]
CPU CUDA API: ───[cudaMemcpy / tensor.item() 阻塞等待]───
GPU Stream 0: ████████████[       大片死寂气泡       ]████
▶ 处方：改用 cudaHostAlloc Pinned Memory + Async、移除热路径 cudaFree 与 .item()/print！

[病症 3：伪串行 — Default Stream 0 同步锁死并发流]
GPU Stream 1: ████████                    ████████
GPU Stream 2:         ████████                    ████████ (本应上下重叠!)
▶ 处方：检查是否误用默认流 0（或开启 --default-stream per-thread），及错误同步 Event！

[病症 4：通信-计算未重叠 — DDP / TP 串行通信]
Compute Strm: ██████████████                    ██████████████
NCCL Stream :               █████ AllReduce ████              (算完才通!)
▶ 处方：Bucketed Backward Hook 边算梯度边异步发射 AllReduce，通信流设高优先级！
```

> **专业技巧**：在 C++ 中用 `nvtxRangePushA("StageName")` / `nvtxRangePop()`（PyTorch 用 `torch.cuda.nvtx.range_push`）给关键阶段打标，再用 `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node` 采集，时间线可读性瞬间提升一个量级。

---

## 3. Nsight Compute (`ncu`) 核心绝学：解码 Top 9 Warp Stall Reasons

进入微观 Kernel 调优后，光看“SM 利用率 40%”完全不知道该改哪行代码。真正能把病灶精确钉死到某一条指令的，是 **`ncu` 的 `WarpStateStats`（Warp Stall Breakdown）**。

### 3.1 底层微架构原理：Warp Scheduler 是如何产生 Stall 的？
现代 NVIDIA GPU 的每个 SM 划分为 **4 个独立 Sub-partition（处理块）**，每个 Sub-partition 配备 1 个 **Warp Scheduler**（理论峰值每周期最多发射 1 条指令，即全 SM 每周期 4 条指令）：
- 每个周期，调度器扫描驻留在本分区的活跃 Warp（Active Warps）：
  - **Eligible Warp（就绪）**：下一条指令所需源操作数已全部到位、目标执行流水线有空槽，随时可发射。
  - **Issued Warp（选中发射）**：调度器从所有 Eligible Warp 中挑出 1 个发射。
  - **Stalled Warp（停顿）**：所有未能发射的活跃 Warp 都会由硬件 PMU 精确记账到唯一一个 **Stall Reason**。

> **核心公式**：平均每次发射等待的周期数 `Warp Cycles Per Issued Instruction` = 各项 Stall 周期之和 + 1。我们的核心任务，就是**盯住占比 Top 2 的红色长条 Stall，对症下药！**

### 3.2 Top 9 Warp Stall Reasons 深度解码与代码级处方表

| Stall 名称 | 硬件微架构根因 | 典型延迟 | 精准代码级优化处方 |
| :--- | :--- | :---: | :--- |
| **`Long Scoreboard`** | **头号常见停顿！** 等待长延迟访存（Global / Local / Texture Memory）数据写回寄存器，依赖该数据的指令卡在 Scoreboard 上 | ~200–450 周期 | ① 确认非合并/跨步访存（查 `Sectors/Request`）；② 改用 `float4` 向量化减少事务；③ 提升复用至 SMEM 或用 `cp.async`/TMA **双缓冲预取**提前发加载；④ 若 Occupancy 过低，降低单线程寄存器数增加活跃 Warp 隐藏延迟 |
| **`Short Scoreboard`** | 等待片上中等延迟单元返回：Shared Memory (`LDS`)、特殊函数 SFU (`MUFU` 如 `exp/rsqrt/sin`)、动态索引寄存器或 `mma` 结果 | ~20–40 周期 | ① 排查 **SMEM Bank Conflict**（看 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared`），加 `+1` Padding 或 XOR Swizzle；② 循环展开（`#pragma unroll`）并**穿插无依赖指令提升 ILP**；③ 用 `exp2f` 替代 `expf` 减少 SFU 压力 |
| **`LG Throttle`** | **Local/Global 访存队列满**（LSU 发射缓冲区堵死），Warp 还没来得及等数据回来，连新的 `LDG`/`STG` 指令都塞不进去了！ | 队列拥塞 | ① 立刻改用 **128-bit 向量化加载（`float4`/`int4`）**——同样搬运 16B，指令数直接砍掉 4 倍，瞬间疏通 LSU 队列！② 查是否发生了 **Register Spill（`LDL`/`STL` 落盘到 Local Memory）**，立刻压低寄存器或拆大局部数组 |
| **`MIO Throttle`** | **Memory I/O 内部指令队列满**（涵盖 Shared Memory、SFU、常量/纹理、Warp Shuffle 等共享队列），常与 `Short Scoreboard` 结伴出现 | 队列拥塞 | ① **重度 Bank Conflict** 导致单条 `LDS` 被拆成 32 次 Replay 堵爆 MIO 队列 → 必须消除 Bank Conflict；② 过度频繁读 SMEM → 把内层循环热点变量提升进寄存器（Register Tiling，如 GEMM 的 8×8 外积寄存器分块） |
| **`Wait`** | **固定短延迟执行依赖（RAW 冒险）**：例如普通 FP32 FMA 指令延迟 4 周期，下一条指令立刻用了它的输出寄存器，且没有足够其他就绪 Warp 顶上 | ~4–6 周期 | 典型 **ILP（指令级并行）不足**！不要写 `sum += a[i];` 单累加器链，改为 **4 路独立累加器** `s0+=...; s1+=...; s2+=...; s3+=...;` 打破连续数据依赖 |
| **`Barrier`** | 线程在 `__syncthreads()` 处死等 Block 内其他慢半拍的 Warp | 取决于最慢 Warp | ① 检查 Block 内是否存在**负载不均或分支发散**（如仅 Warp 0 做额外归约）；② 把超大 Block（1024 线程）调小到 128/256 降低同步跨度；③ 用 Warp 级 `__shfl_sync` 或 Hopper 异步 `mbarrier` 取代全块同步 |
| **`Math Pipe Throttle`** | 算术执行流水线（FP32 ALU / Tensor Core / INT32）已被彻底打满，排队等发射槽 | 硬件饱和 | **通常是极好的信号（Compute-Bound 达标）！** 进一步提速只能换更高吞吐指令（如 FP32 → FP16/BF16/FP8 Tensor Core）、算法级减 FLOPs，或消除循环内多余的整数寻址算术（`IMAD` 抢占算术管线） |
| **`Drain`** | Kernel 已执行到 `EXIT`，但退出前必须等待所有挂起的全局写操作（`STG`）完成落盘 | 尾延迟 | 仅在极短小 Kernel 中占比显著；说明单线程工作量太轻，应做 **Grid-Stride / 线程粗化** 或算子融合 |
| **`Not Selected`** | **黄金好信号！** 该 Warp 已经完全就绪（Eligible），仅仅因为调度器同一周期选了另一个同样就绪的 Warp | 0（非瓶颈） | 说明 **TLP（线程级并行）极其充足，访存和指令延迟已被完美隐藏**！此时再盲目追求提高 Occupancy 毫无收益 |

---

## 4. `ncu` 实战排错决策树与精准低开销采集命令

### 4.1 五步闭环定位决策树
```text
Step 1: 看 SpeedOfLight (SOL)
  ├─ Compute > 75% 或 Memory > 75% ──► 接近当前算法硬件极限，考虑算法重构/更低精度/融合
  └─ 二者均 < 60%（最值得深挖的“双低”黄金优化区！）──► 进入 Step 2

Step 2: 查 LaunchStats & Occupancy
  ├─ Grid 块数 < 2 × SM 数量 ──► Tail Effect / GPU 喂不饱，加大并行切分（如 Split-K）
  └─ Achieved Occupancy 极低 ──► 查 Limiter（Registers / SMEM / Block Size）

Step 3: 查 Warp Stall Top 2（结合 -lineinfo 源码关联）
  ├─ Long Scoreboard / LG Throttle ──► 转 Step 4（内存效率审计）
  ├─ Short Scoreboard / MIO Throttle ──► 查 SMEM Bank Conflict 与 SFU 指令占比
  └─ Wait / Barrier ──► 增大 ILP 多路累加 / 缩小同步范围

Step 4: MemoryWorkloadAnalysis 深度审计
  ├─ Global Load Efficiency (Sectors/Request 理想=4 for 32B/128B 合并，远大于 4 说明跨步!)
  ├─ Local Memory Sectors > 0 ──► 发现 Register Spill! 查 -Xptxas -v 寄存器数与动态索引数组
  └─ L1/L2 Hit Rate 极低 ──► 引入 SMEM Tiling 或调整 Block 遍历顺序 (L2 Swizzle)

Step 5: Source / SASS 逐行核验
  └─ 核对热点行是否生成理想指令：LDG.E.128 (合并向量读)、FFMA (融合乘加)、无 LDL/STL 溢出
```

### 4.2 告别 `--set full` 龟速采集：生产级精准 `ncu` 命令模板
`ncu --set full` 会重放 Kernel 30~50 遍采集数千项指标，大模型 Kernel 跑一次耗时数十分钟。实战中按需指定精简 Section 与精确过滤条件：

```bash
# 1. 编译务必带 -lineinfo（零运行时性能损耗，却能让 ncu 精确关联到每一行 C++/CUDA 源码！）
nvcc -O3 -lineinfo -Xptxas -v -arch=sm_89 kernel.cu -o bench

# 2. 极速核心诊断采集（仅采 SOL + 访存 + 占用率 + Warp Stall，跳过前 5 次 Warmup，只采 1 次）
ncu --section SpeedOfLight \
    --section MemoryWorkloadAnalysis \
    --section Occupancy \
    --section WarpStateStats \
    --section SourceCounters \
    --launch-skip 5 --launch-count 1 \
    -k "regex:my_matmul.*" \
    -o profile_report ./bench

# 3. 命令行直接抓取最核心的 6 个微架构指标做自动化回归对比
ncu --metrics \
  sm__throughput.avg.pct_of_peak_sustained_elapsed,\
  dram__throughput.avg.pct_of_peak_sustained_elapsed,\
  sm__warps_active.avg.pct_of_peak_sustained_active,\
  smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,\
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
  l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum \
  --launch-skip 5 --launch-count 1 ./bench
```

---

## 5. 高频面试追问

1. **Q：为什么有些顶级手写 GEMM Kernel 的 `Achieved Occupancy` 只有 25%~33%，性能却暴打 100% Occupancy 的版本？（Volkov 的经典洞察）**
   - **A**：提高 Occupancy（TLP，线程级并行）的本质目的是**隐藏指令与访存延迟**；但它不是唯一手段！当单线程使用大量寄存器（如 160~255 个，拉低 Occupancy 至 25%）来做 **大尺寸 Register Tiling（如每线程计算 8×8 = 64 个输出元素）** 时，获得了三重巨大收益：① **极高 ILP（指令级并行）**——同一线程内就能靠 64 个独立累加器把 FMA 流水线塞满；② **SMEM 带宽需求骤降 8 倍**——每 8+8=16 次 SMEM 读产出 64 次 FMA，彻底消除 `MIO Throttle`；③ 只要每 SM 仍有足够 Warp + 双缓冲预取掩盖延迟，低 Occupancy + 高 ILP 反而能逼近 95% 峰值算力！
2. **Q：`ncu` 里看到 `Theoretical Occupancy` 是 100%，但 `Achieved Occupancy` 只有 35%，可能的原因有哪些？**
   - **A**：理论占用率只看静态资源配额（寄存器/SMEM/Block Size），而实际占用率是运行期的加权平均值，两者悬殊通常有三大元凶：① **Grid 规模太小**，连全卡 SM 都没铺满；② **Wave Quantization（波次量化长尾）**，例如 100 个 SM 发射了 110 个 Block，第一波 100 块满载，第二波仅 10 块跑满整个周期，把平均占用率硬生生拉低近半；③ **Block 内严重负载不均（Workload Imbalance）**，一个 Block 里绝大部分 Warp 早早跑完退出，只剩 1~2 个长尾 Warp 拖着整个 Block 占坑不释放。
3. **Q：在 `ncu` 中看到大量 `LDL` / `STL` 指令（Local Memory 访问），但我的代码里明明只声明了一个 `float tmp[8]`，为什么会溢出？**
   - **A**：GPU 的寄存器文件是**不支持运行时动态下标寻址**的！只要代码中对局部数组 `tmp[i]` 的索引 `i` 在编译期无法被确定为常量（例如循环未完全展开，或 `i` 依赖 `threadIdx.x` / 运行时输入），编译器就**被迫把整个 `tmp` 数组放进 Local Memory**。解决方法：对常量界循环强制加 `#pragma unroll`，确保所有局部数组下标在编译期被静态展开为独立标量寄存器！
