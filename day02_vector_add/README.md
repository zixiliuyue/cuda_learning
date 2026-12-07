# Day 2: 向量加法 — CUDA 执行模型与线程层次

## 学习目标

1. 一维线程组织的实际应用 — 每个线程处理一个数组元素
2. 全局线程 ID 的正确计算: `tid = blockIdx.x * blockDim.x + threadIdx.x`
3. 边界检查 — 防止线程访问超出数组范围的内存
4. GPU 结果与 CPU 结果对比验证
5. 使用 `CUDA_SAFE_CALL` 宏进行错误检查
6. 使用 `GpuTimer` 测量 Kernel 执行时间

## 核心概念

### 全局线程 ID 计算

```cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
```

这是 CUDA 编程中最常用的索引计算方式。

### 边界检查

```cpp
if (tid < n) {
    d_c[tid] = d_a[tid] + d_b[tid];
}
```

由于 Block 数量是向上取整的，最后几个 Block 中的部分线程可能会超出数组范围，必须通过 `if (tid < n)` 进行边界保护。

### Grid 维度计算

```cpp
int grid_size = (total_threads + block_size - 1) / block_size;
```

向上取整除法，确保覆盖所有元素。

## 线程分配策略

- 向量长度 N = 1,000,000
- 每个 Block 256 个线程（Warp 大小的整数倍）
- Block 数量 = (1,000,000 + 255) / 256 = 3907
- 总线程数 = 3907 * 256 = 1,000,192（多余 192 个线程通过边界检查跳过）

## 编译与运行

```powershell
cd day02_vector_add
.\build.bat
.\build\Release\vector_add.exe
```

## 练习题

1. 修改 `VECTOR_SIZE` 为不是 256 的整数倍的数值，验证边界检查是否生效
2. 将 `THREADS_PER_BLOCK` 改为 128 或 512，观察性能变化
3. 如果不加 `if (tid < n)` 边界检查，程序会发生什么？

---

## 验收标准

达到以下几点，说明你已掌握本天内容：

1. 程序打印出 Kernel 启动配置：`Block 维度 256`、`Grid 维度 3907 Blocks`、`总线程数 1000192`、`多余线程 192 个`，与向上取整的线程分配策略一致。
2. 「结果预览」表格中 GPU C[i] 与 CPU C[i] 数值逐列吻合，且性能总结的「结果验证」显示 **通过**（程序返回码为 0）。
3. 能在「性能总结」里读出 GPU Kernel 时间、CPU 计算时间与 GPU 加速比，并理解此处 Kernel 计时不含 H2D/D2H 传输开销。
4. 理解 100 万元素向量属于访存密集型（memory-bound）任务，加速比受显存带宽限制，而非无限增大。

## 动手挑战

基于 [main.cu](src/main.cu) 中的 `vector_add_kernel` 循序渐进地练习：

1. **验证边界检查**：将 `VECTOR_SIZE` 改为非 256 整数倍的值（如 1000003），确认多余线程数变化且结果仍验证通过；再临时去掉 `if (tid < n)`，观察是否触发非法内存访问错误。
2. **对比 Block 尺寸性能**：把 `THREADS_PER_BLOCK` 依次设为 64、128、256、512，记录每次的 Kernel 时间与加速比，找出本机的最优配置。
3. **改用统一内存**：把 `cudaMalloc` + `cudaMemcpy` 改写为 `cudaMallocManaged` 版本，去掉显式 H2D/D2H 拷贝，对比代码简洁度与端到端耗时的变化。

---

## 学习笔记与扩展讨论总结

围绕 [main.cu](src/main.cu)、[timer.h](../common/include/timer.h) 与 [math_utils.h](../common/include/math_utils.h) 展开的底层原理与工业延伸笔记。

---

### 1. C / C++ 语法与基础库约定

* **Doxygen 文档注释**：
  * `/** @brief ... */`：说明紧跟在后面的符号（IDE 悬停或生成文档时会识别 `@brief` 摘要）。
  * `/**< ... */`：带 `<` 表示注释紧贴**同一行前面**的字段（如 `cudaEvent_t start_event; /**< ... */`）。
* **预处理器宏（`#define`）**：
  * 本质是在正式编译前由预处理器执行的**纯文本替换规则**，编译器看不见宏本身；不占内存、无类型检查，行尾**不写 `=` 和 `;`**。
  * 现代 C++ 中纯数值常量优先用 `constexpr`；宏主要不可替代的场景是头文件保护、条件编译（`#ifdef`）以及需要捕获调用点 `__FILE__` / `__LINE__` 的检查宏（如 `CUDA_SAFE_CALL`）。
* **标准库分工**：
  * `<stdio.h>`：输入输出相关（`printf`、`fprintf`、`stderr`、文件读写）。
  * `<stdlib.h>`：通用工具基础设施（`malloc` / `free`、`exit` / `EXIT_FAILURE`、`rand` / `srand`）。
* **随机种子 `srand((unsigned int)time(NULL))`**：
  * `rand()` 是确定性递推伪随机数，不设种子每次运行序列完全相同；用当前 Unix 秒级时间戳初始化起点可让每次运行的测试向量不同。
  * 同一程序初始化前只需调用一次；由于 `time(NULL)` 精度为 1 秒，1 秒内连续重复调用会把种子重置为相同值，导致不同数组拿到完全相同的序列。

---

### 2. 硬件线程对齐、浮点容差与单位换算

* **Warp 大小为什么是 32**：
  * `32` 由 NVIDIA GPU 底层硬件架构定义（SIMT 调度与执行的最小单元就是一个 32 线程的 Warp）。
  * Block 线程数设为 32 的整数倍（如 `THREADS_PER_BLOCK = 256`，即 8 个 Warp）可避免尾部 Warp 出现空转通道。Kernel 内可通过内置只读变量 `warpSize` 获取，主机端可通过 `cudaDeviceProp::warpSize` 查询。
* **浮点容差 `TOLERANCE = 1e-5f`**：
  * 二进制浮点表示本身存在舍入误差，且 GPU 与 CPU 的计算顺序（并行归约）及指令集（如 FMA 融合乘加只舍入一次）存在差异，因此不能用 `==` 直接比较结果。
  * `1e-5f` 后缀 `f` 显式声明为 `float`（避免默认变成 `double` 引发隐式类型转换）。[math_utils.h](../common/include/math_utils.h) 中采用相对误差公式 `|a - b| / max(|a|, |b|, 1.0) > tolerance` 进行稳健校验。
* **字节计算与单位 `MB` vs `Mb`**：
  * `size_t bytes = VECTOR_SIZE * sizeof(float);` 中 `sizeof` 返回 `size_t`，乘法会自动提升类型防止大数组时 `int` 溢出（100 万元素占 `4,000,000` 字节）。
  * `bytes / (1024.0 * 1024.0)` 用 `.0` 强制走 `double` 浮点除法，避免整数除法截断和 `printf` 格式符错配；结果为 `3.81 MB`（内存领域习惯将 `1024 * 1024` 标作 `MB`，严格二进制单位为 `MiB`）。
  * **`MB`（Megabyte，兆字节）≠ `Mb`（Megabit，兆比特）**：`1 Byte = 8 bits`，两者差 8 倍；内存/显存/文件大小用大写 `B`（`MB`/`GB`），网络带宽和通信速率用小写 `b`（`Mb`/`Mbps`）。

---

### 3. CUDA 事件（`cudaEvent_t`）的本质与多用途

* **`cudaEvent_t` 是什么**：
  * 在驱动头文件 `driver_types.h` 中定义为 `typedef struct CUevent_st *cudaEvent_t;`——是一个**指向未公开内部结构体的不透明句柄（指针）**，在 Driver API 中对应 `CUevent`。
  * 注意区分概念：它是 **Event（事件 / GPU 执行流里程碑）**，而不是 Time（时间）；只是在默认标志下，GPU 经过该事件点时会顺便记录硬件时间戳。
  * 仅声明 `cudaEvent_t ev;` 时只是未初始化的野指针；调用 `cudaEventCreate(&ev)` 才会在当前设备上分配底层事件对象（默认使用 `cudaEventDefault` 标志）并初始化句柄，用完须调用 `cudaEventDestroy` 释放。
* **`cudaEventRecord` 不止用于计时**：
  * 它的本质是捕获调用瞬间指定 `stream` 内已排队的全部任务；除计时（`cudaEventElapsedTime`）外，核心工程用途包括：
    1. **流间同步**：`cudaStreamWaitEvent(streamB, ev, 0)`，让流 B 在 GPU 侧等待流 A 完成，全程不阻塞 CPU（详见 [Day 10 流与异步](../day10_streams/README.md)）。
    2. **局部同步**：`cudaEventSynchronize(ev)`，让 CPU 只阻塞到特定阶段完成，而不像 `cudaDeviceSynchronize()` 那样卡死整张卡的所有流。
    3. **非阻塞进度查询**：`cudaEventQuery(ev)`，返回 `cudaSuccess` 或 `cudaErrorNotReady`。
    4. **跨进程同步**：导出 `cudaIpcEventHandle_t` 供其他进程打开同步。
* **创建标志位（`cudaEventCreateWithFlags`）**：
  * `cudaEventDefault`：开启计时 + CPU 自旋忙等（低延迟，占 CPU）。
  * `cudaEventBlockingSync`：CPU 等待时休眠让出核心（适合长耗时任务/高并发服务）。
  * `cudaEventDisableTiming`：关闭时间戳记录，纯同步场景（配合 `cudaStreamWaitEvent`/`cudaEventQuery`）性能最优。
  * `cudaEventInterprocess`：跨进程事件（必须同时设置 `cudaEventDisableTiming`）。

---

### 4. 主机-设备传输开销、直接读盘与大模型数据流全景（重点）

#### 4.1 为什么 `main.cu` 要先在主机初始化再 H2D 拷贝，而不直接在 GPU 初始化？

1. **CPU 对照验证需求**：程序第 7 步要在 CPU 端运行 `vector_add_cpu` 生成参考答案。如果输入数据只在 GPU 上随机生成，CPU 验算前反而要额外做两次 D2H 拷贝把 `A`、`B` 拉回主机。
2. **真实物理数据来源**：在常规计算架构中，GPU 不会主动读硬盘或接网络请求，原始数据天然诞生或落盘在主机端，必须经 `H2D` 送入显存。
3. **教学目的**：Day 2 故意拆分 `timer_h2d`、`timer_kernel`、`timer_d2h`，揭示对于向量加法这种低算术强度（Memory-bound）的算子，**真正昂贵的往往不是 GPU 计算本身，而是 PCIe 数据搬运**。

> **什么时候直接在 GPU 初始化？** 若数据不需要 CPU 侧原始副本（如输出缓冲清零、全零矩阵、纯 GPU 仿真/Dropout 掩码），直接用 `cudaMemset`、初始化 Kernel 或 `cuRAND` 在显存就地生成，不要走 PCIe 拷贝。

#### 4.2 `timer_h2d` 消耗时间的两层底层原因

按当前 `VECTOR_SIZE = 1000000` 计算，第一次 `timer_h2d` 拷贝 `h_a` 与 `h_b` 两个向量，总传输量为 `3.81 MB × 2 ≈ 7.63 MB`。时间主要消耗在以下两步：

1. **普通 `malloc` 触发的隐形二次拷贝**：`malloc` 分配的是**可分页内存（Pageable Memory）**，操作系统随时可能换出或改变其物理页，GPU DMA 引擎不能直接安全读取。驱动在底层必须先由 CPU 把数据拷贝到内置的**锁页中转缓冲区（Pinned Bounce Buffer）**，再发起 DMA。
2. **PCIe 总线带宽墙**：GPU 显存内部带宽可达数百 GB/s 至数 TB/s，而 PCIe 3.0/4.0 x16 有效带宽仅约十余至二十余 GB/s，相差数十倍。

#### 4.3 CUDA 能否绕过主机内存直接读文件？

对比三条从存储到显存的物理 I/O 路径架构：

![存储介质到 GPU 显存的三条物理 I/O 路径对比架构图](assets/cuda_io_paths.svg)

* **常规 POSIX I/O（`fopen` / `fread`）不能绕过内存**：文件系统和页缓存（Page Cache）归 CPU 与操作系统管，GPU 无法直接识别文件描述符。
* **专用方案可以（GPUDirect Storage，GDS）**：由于 NVMe 控制器与 GPU 同处 PCIe 总线上，GDS（`cuFileRead` 等 API）通过 PCIe 点对点（P2P）DMA 直接将存储块写入显存，详见 [Day 86 GPUDirect Storage](../day86_gpudirect_storage/README.md)。
* **GDS 的硬限制（为何不是所有程序都默认用它）**：
  1. 要求 Linux 服务器架构、支持 P2P 的 PCIe 拓扑、`nvidia-fs` 内核驱动及特定 NVMe/并行存储；
  2. 要求类似 `O_DIRECT` 的块对齐（如 4KB 对齐）且**绕过系统 Page Cache**（无内核缓存加速，小文件/随机读取反而性能差）；
  3. GPU 只适合直接吃**规整的原始二进制大块**（如权重、Tensor），无法直接高效解析 JSON/CSV/压缩包等复杂文本格式。

#### 4.4 现代大模型训练（TB ~ PB 级数据）到底是怎么读的？

大模型训练动辄面对 TB~PB 级语料和成百上千张 GPU，工程界的核心目标不是“单独追求单次读盘更快”，而是**通过分层流水线与异步重叠（Time Hiding），让 GPU 算力永远不饿死（数据等待时间为 0）**。完整的数据流与时序架构如下（可结合 [Day 85 存储与数据加载瓶颈](../day85_storage/README.md) 深入理解）：

![现代大模型训练海量数据读取全景架构图](assets/llm_data_pipeline.svg)

实际生产由以上架构图中的 **5 个关键环节** 协同完成：

1. **存储层：离线二进制打包，彻底消灭“小文件爆炸”**
   * 如果直接存几千万个 `.txt` 或 `.jpg` 独立小文件，并行文件系统（Lustre / GPFS）或对象存储（S3）的**元数据服务（MDS）和随机 IOPS 会瞬间被打爆**，实际带宽连 5% 都跑不到。
   * **大语言模型（LLM）做法**：训练开始**前**，用数百个 CPU 核离线完成清洗、去重和分词（Tokenize），将海量文本转换成纯整数 Token ID，拼成**超大连续二进制文件**（例如 Megatron-LM 的 `.bin` 数据文件 + `.idx` 样本偏移索引文件）。训练循环中**完全没有文本解析和分词开销**。
   * **多模态做法**：打包成 **WebDataset（`.tar` 分片）**、**TFRecord** 或 **Parquet**（每个分片 100MB~1GB），将海量小文件随机读变为大块顺序流式读。
2. **文件读取与映射：`mmap` 内存映射 vs 分布式流式拉取（Streaming）**
   * **数据集放得下（几十 GB ~ 数 TB `.bin`）**：使用 **`mmap`** 把大文件直接映射到进程虚拟地址空间。不会一口气占满物理内存，而是按训练索引触发缺页中断、由内核按页加载进 Page Cache；单机多进程之间还能天然共享只读页缓存。
   * **数据集极大（几十 TB ~ PB 级，本地盘装不下）**：使用 **Streaming 流式加载**（如 Mosaic Streaming / WebDataset over S3/Lustre），后台线程按序提前从远端拉取未来几个分片到本地 NVMe 缓存或环形内存缓冲区，用完即淘汰。
3. **样本组装与乱序：两级 Shuffle + Sequence Packing**
   * **两级 Shuffle**：先打乱分片文件（Shard）读取顺序，再在内存维护一个固定大小的 Shuffle Buffer 随机采样，避免物理磁盘随机寻道。
   * **Sequence Packing（序列拼接）**：文章长短不一，直接补零（Padding）会白白浪费 GPU 矩阵算力；在预处理或 CPU 组装阶段将多篇短文本拼满固定上下文长度（如 `4096` / `8192` Tokens，中间以 `<EOS>` 分隔），让每个 Batch 几乎 100% 都是有效计算。
4. **H2D 传输关键：CPU 多进程预取 + 锁页内存 + 异步流重叠（见架构图下半部时序）**
   * 这正是 PyTorch `DataLoader(num_workers=4~8, prefetch_factor=2~4, pin_memory=True, persistent_workers=True)` 配合 `.to('cuda', non_blocking=True)` 的底层机制。
   * 只要 `CPU 准备 + PCIe 传输时间 < GPU 前向/反向计算时间`（例如传输只花 5~15ms，计算要 100~300ms），PCIe 与读盘耗时就被 GPU 计算**完全掩盖**了。
5. **多机多卡分工读数：避免重复读爆存储**
   * 在 3D 并行（DP 数据并行 × TP 张量并行 × PP 流水线并行）集群中，同一组 TP/PP 模型切片内的多张卡处理的是**同一份 Batch 数据**。
   * 工程上不会让 8 张卡同时去存储各自读一遍同一份数据，而是**仅由组内主进程（如 TP Rank 0）读入并推入显存，再通过节点内高带宽 NVLink（NCCL Broadcast）瞬间广播给同组其他卡**；不同 DP 副本之间则按 `dp_rank` 切分互不重叠的分片，保证总体读取吞吐随节点线性扩展。

#### 4.5 方案选型速查：什么时候用普通流水线，什么时候才用 GDS？

| 场景 | 主流读取方案 | 为什么这么选 |
| :--- | :--- | :--- |
| **Day 2 教学 / 单机小实验** | `malloc` + 同步 `cudaMemcpy` | 代码直观，便于测量对比 PCIe 与 Kernel 耗时 |
| **LLM 预训练/微调样本读取** | 离线 `.bin/.idx` + `mmap` + `pin_memory` + `cudaMemcpyAsync` | 单个文本 Batch 极小（KB~MB 级），异步重叠已能做到 0 等待，且能充分利用 OS Page Cache |
| **多模态视频 / 高清图像训练** | **GDS（直读显存）+ NVIDIA DALI（GPU 硬解码/增强）** | 原始视频/图片解压极吃 CPU，CPU 会成为瓶颈，需把读盘与解码全迁进 GPU |
| **大模型 Checkpoint 加载/保存** | **GPUDirect Storage（`cuFile`） / GPUDirect RDMA** | 权重动辄数百 GB~TB 且无需 CPU 解析，直写/直读显存可打满硬件带宽，将恢复时间从数十分钟缩至数十秒 |

