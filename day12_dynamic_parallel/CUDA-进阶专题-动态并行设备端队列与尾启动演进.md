# CUDA 进阶专题：动态并行设备端队列与尾启动演进（CDP1 → CDP2）

> **本篇定位**：[Day 12 README](./README.md) 介绍了设备端启动子 Kernel 的基础写法与 CUDA Graph 的创建步骤；本专题聚焦**动态并行（CUDA Dynamic Parallelism, CDP）的硬件执行模型演进**——为什么 CUDA 12+ 废弃了 CDP1 的设备端同步并转向 **CDP2 尾启动（Tail Launch）**、设备端挂起队列溢出的隐蔽崩溃机制，以及在真实生产中如何权衡 **CDP2 vs 持久化线程（Persistent Threads）/ Worklist BFS vs Device Graph Launch**。  
> **关联阅读**：[Day 12 README](./README.md) · [Day 10 CUDA 流与硬件队列](../day10_streams/CUDA-专题-CUDA流隐式同步陷阱与硬件拷贝引擎.md) · [Day 18 图遍历 BFS](../day18_graph_bfs/README.md) · [Day 92 CUDA Graph 进阶](../day92_cuda_graph/README.md)

---

## 一、CDP1 到 CDP2 的范式巨变：告别昂贵的父网格挂起

早期动态并行（**CDP1**）允许父 Kernel 启动子 Kernel 后，直接在设备端调用 `cudaDeviceSynchronize()` 等待子 Kernel 结束并读取其结果。这一机制在硬件上代价极其惨重：

```text
【CDP1 反模式（已废弃，sm_90+ 彻底移除！）】
  Parent Block 运行 ──► 启动 Child Grid ──► 调用设备端 cudaDeviceSynchronize()
         │                                           │
         ▼                                           ▼
  硬件被迫暂停 Parent Block，将整个 Block 的        若递归深度大或 Block 多，
  寄存器 + Shared Memory 全部快照转存到 DRAM！ ──► 巨额显存备份开销 + 严重 SM 死锁风险！

【CDP2 现代范式（CUDA 12+，零状态转存、无阻塞延续）】
  Parent Grid 运行 ──► 向内置尾流提交 Child Grid (cudaStreamTailLaunch) ──► Parent 直接退出释放 SM！
                                                                                 │
                              硬件检测到 Parent Grid 所有 Block 结束后自动触发 ◄──┘
                                                  │
                                                  ▼
                                        Child Grid 无缝启动！
```

### CDP2 两大内置虚拟流（Built-in Streams）

在 CUDA 12+ 编译模式（默认启用 CDP2，需 `-rdc=true` 并链接 `cudadevrt`）中，设备端彻底禁用了父等子的同步模式，取而代之的是两个极具表达力的内置流句柄：

| 内置流句柄 | 语义与执行时机 | 典型应用场景 |
| :--- | :--- | :--- |
| **`cudaStreamFireAndForget`** | **即发即忘**：子 Grid 立即进入调度队列，与父 Grid 并发执行，**父子之间无完成顺序保证**（注意：外部 Host 仍会等所有后代 Grid 完成后才认为原父流完成） | 相互独立的递归子任务分解（如快速排序、四叉树分治） |
| **`cudaStreamTailLaunch`** | **尾启动（Continuation-Passing Style）**：子 Grid 排入当前 Grid 的尾部队列，**严格等待父 Grid 全部 Block 执行完毕并释放 SM 资源后**才自动拉起 | 迭代收敛算法、多阶段自适应网格细化（AMR）、替代“父算完→等子→汇总”的传统递归 |

### 代码对照：用 `cudaStreamTailLaunch` 优雅实现迭代延续

```cpp
// 编译要求：nvcc -arch=sm_89 -rdc=true tail_launch.cu -lcudadevrt
__global__ void adaptive_step_kernel(float* data, int* d_active_count, int step, int max_steps) {
    // ... 当前轮次并行计算，并统计下一轮仍需细化的任务数写入 *d_active_count ...
    __syncthreads();

    // 仅由整个 Grid 的一个代表线程决定是否拉起下一轮（零 CPU 往返！）
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int next_tasks = *d_active_count;
        if (next_tasks > 0 && step + 1 < max_steps) {
            int next_blocks = (next_tasks + 255) / 256;
            // 尾启动：父 Grid 立刻安全退出释放所有寄存器/SMEM，结束后硬件自动启动下一轮！
            adaptive_step_kernel<<<next_blocks, 256, 0, cudaStreamTailLaunch>>>(
                data, d_active_count, step + 1, max_steps);
        }
    }
}
```

---

## 二、设备端挂起启动池（Pending Launch Pool）溢出陷阱

GPU 硬件用于存放设备端尚未执行的子 Kernel 描述符的缓冲池空间是**有限的**，由 `cudaLimitDevRuntimePendingLaunchCount` 控制（**默认上限仅为 2,048 个挂起启动**）：

1. **固定池溢出降级**：当设备端并发提交的子启动数超过 2,048 时，系统会尝试溢出到虚拟化后备显存池（性能急剧下降）；若后备池也耗尽，后续子 Kernel 启动会**静默失败**（若未在设备端检查 `cudaGetLastError()`，程序将产生极难定位的静默算错！）。
2. **显式扩容**：若算法确实需要大量并发子启动，必须在 Host 端启动父 Kernel 前调大限额：
   ```cpp
   // 扩容挂起启动池至 65536（会消耗对应比例的设备端显存作为管理缓冲）
   cudaDeviceSetLimit(cudaLimitDevRuntimePendingLaunchCount, 65536);
   ```
3. **细粒度启动灾难**：像入门示例里那样让每个线程发射一个 `child_kernel<<<1, 1>>>` 是性能毒药！设备端启动一次子 Kernel 仍有 **~2 ~ 10 µs** 调度开销，且单线程 Grid 会让 SM 99% 的核心处于闲置状态。**铁律：只做粗粒度动态启动，或在 Warp/Block 内聚合任务后由单个代表线程发射大 Grid！**

---

## 三、工程终极权衡：CDP2 vs Persistent Worklist vs Device Graph Launch

在真实高性能算子开发中，动态并行往往**不是最快的方案**。理解三者的边界是资深 GPU 工程师的必备素养：

| 方案 | 核心机制 | 启动延迟 | 负载均衡与扩展性 | 最佳适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **CDP2 (`TailLaunch` / `FireAndForget`)** | 设备端直接 `<<<>>>` 动态拉起新 Grid | ~2 – 10 µs/次 | 适合极度不规则、层级动态膨胀的粗粒度任务 | 自适应网格细化（AMR）、超大规模不均衡树/八叉树遍历 |
| **持久化线程 + 全局 Worklist** | 启动固定数量 Block 驻留 SM，循环从无锁队列 `atomicAdd` 抢任务 | **~0 µs（零重启）** | **极高**，适合海量细粒度任务，但需小心跨 Block 死锁与内存序 | **图遍历 BFS（[Day 18](../day18_graph_bfs/README.md)）**、稀疏矩阵/光线追踪任务队列、动态负载分片 |
| **Device-Side CUDA Graph Launch (CUDA 12+)** | 预先在 Host 建好带条件节点（Conditional Node）的 Graph，设备端用 `cudaGraphLaunch` 触发整张子图 | **极低（微秒级拉起整图）** | 拓扑固定但控制流动态（如 `if/while` 提前终止） | LLM 推理早退、迭代求解器、固定多算子流水线的设备端循环 |

### 一句话工程决策法则

- 如果动态任务是**海量细粒度元素**（比如图 BFS 每一层扩展几万个邻居节点）：**毫不犹豫选择 Persistent Kernel + Worklist + Warp 聚合原子加**（见 [Day 09 `atomicAggInc`](../day09_reduction/CUDA-专题-Warp级原语与现代无锁并行归约.md)），性能可碾压 CDP 一个数量级；
- 如果子任务**本身就是需要成百上千个线程协同的大块工作**，且无法在 Host 预知规模：使用 **CDP2 `cudaStreamTailLaunch` / `cudaStreamFireAndForget`**；
- 如果任务结构固定、只是**循环次数或分支走向依赖 GPU 计算结果**：首选 **CUDA 12+ Device-Side Graph Launch / Conditional Graph Nodes**（详见 [Day 92 CUDA Graph](../day92_cuda_graph/README.md)）。

---

## 四、调试与排错提示

- **检查设备端启动错误**：设备端 `<<<>>>` 后无法直接 `printf` 捕获异步子 Kernel 崩溃，务必开启 `compute-sanitizer --tool memcheck ./dynamic_parallel` 捕获挂起池溢出或子 Kernel 越界；
- **编译与性能副作用**：开启 `-rdc=true`（Separable Compilation）会阻止编译器跨翻译单元激进内联，**切忌把普通高性能算子（如 GEMM）和 CDP 代码混在同一个开启 `-rdc=true` 的编译目标里**，应隔离编译单元。
