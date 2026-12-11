# Day 5: GPU 设备查询与性能基准

## 学习目标

1. 使用 `cudaGetDeviceProperties` 获取设备详细信息
2. 理解 GPU 硬件参数的含义（SM数、Warp大小、寄存器等）
3. 计算 GPU 的理论峰值性能
4. 运行内存带宽基准测试
5. 了解 Compute Capability 与功能特性的关系

## 核心概念

### 关键硬件参数

| 参数 | 含义 |
|------|------|
| Compute Capability | 计算能力版本，决定支持的 CUDA 特性 |
| SM | Streaming Multiprocessor，GPU 的核心计算单元 |
| Warp | 32 个线程组成的执行单元 |
| 共享内存 | 每个 SM 上的高速缓存 |
| 寄存器 | 每个线程的私有高速存储 |

### Compute Capability 演进

| CC | 架构 | 关键特性 |
|----|------|----------|
| 3.x | Kepler | 统一内存、动态并行 |
| 5.x | Maxwell | FP16 |
| 6.x | Pascal | Pascal 架构优化 |
| 7.x | Turing/Volta | Tensor Core、独立线程调度 |
| 8.x | Ampere | 第三代 Tensor Core |
| 9.x | Ada Lovelace | Ada 架构优化 |
| 10.x+ | Blackwell | FP8/FP4、第五代 Tensor Core |

## 编译与运行

```powershell
cd day05_device_query
.\build.bat
.\build\Release\device_query.exe
```

---

## 验收标准

达到以下几点，说明你已掌握本天内容：

1. 程序打印出「检测到 N 个 CUDA 设备」，并对每个设备输出完整的【基本信息】【计算资源】【内存资源】【维度限制】【特性支持】五大分区，能读懂 SM 数量、Warp 大小、每 Block 最大线程数等字段。
2. 能从输出中读出本机 GPU 的计算能力（CC major.minor），并对照【Compute Capability x.x 特性】列表判断它是否支持 FP16、Tensor Core、FP8/FP4 等特性。
3. 「显存带宽基准测试」表格针对 16/64/256/1024 MB 四档数据，打印出 H2D、D2H、设备内拷贝三列带宽（GB/s），且随数据增大带宽趋于稳定并接近理论显存带宽量级。
4. 理解程序中理论显存带宽的计算式 `2 * 显存频率 * 总线宽度 / 8`，以及为何设备内拷贝带宽按 `bytes * 2`（一读一写）计算。

## 动手挑战

基于 [main.cu](src/main.cu) 中的 `print_device_details` 与 `run_bandwidth_benchmark` 循序渐进地练习：

1. **扩展基准数据档位**：修改 `sizes_mb[]` 数组（如新增 4、2048 MB），观察小数据下 H2D/D2H 带宽偏低（固定启动开销占比大）、大数据下带宽趋于饱和的现象。
2. **计算带宽利用率**：在带宽测试中把实测的「设备内拷贝带宽」与 `print_device_details` 算出的「理论显存带宽」相除，打印出带宽利用率百分比，评估访存效率。
3. **改进带宽测试 Kernel**：让 `bandwidth_test_kernel` 采用 grid-stride loop（每个线程处理多个元素），或改用 `float4` 向量化访问，对比设备内拷贝带宽是否提升。

---

## 架构图解

![GPU 硬件存储层次与带宽阶梯](assets/gpu_architecture_hierarchy.svg)

---

## 学习笔记与扩展讨论总结

围绕 [main.cu](src/main.cu) 与公共头文件 [cuda_utils.h](../common/include/cuda_utils.h) 中的理论显存带宽算式，以及底层显存硬件路线差异展开的补充解析。

### 1. 理论显存带宽计算公式原理解析

在 [cuda_utils.h](../common/include/cuda_utils.h)（`print_device_info`）与 [main.cu](src/main.cu) 中，理论显存带宽按以下公式计算：

```c
// 显存带宽的理论值 = 2 (DDR双倍速率) * 显存频率 * 总线位宽 / 8
double bandwidth_gbps = 2.0 * (double)mem_clock_khz * 1000.0 * (mem_bus_width / 8.0) / 1e9;
```

可以把显存总线想象成一条多车道高速公路：**每秒搬运的总字节数 = 每秒发车次数 × 每趟车并行运送的字节数**。逐项拆解如下：

1. **显存频率（`mem_clock_khz * 1000.0`）**：`cudaDevAttrMemoryClockRate` 返回显存时钟频率，单位为 `kHz`，乘以 `1000.0` 换算为 `Hz`（每秒时钟周期数）。
2. **`× 2.0`（DDR 双倍速率）**：早期的单倍速率内存只在时钟方波的**上升沿**传输 1 次数据；**DDR（Double Data Rate）** 在时钟**上升沿和下降沿各传输 1 次**，因此每个时钟周期发送 **2 趟**，`2 × 显存频率` 就是单根引脚每秒的传输次数（Transfers/s）。
3. **总线位宽（`mem_bus_width`）**：`cudaDevAttrGlobalMemoryBusWidth` 返回 GPU 与显存之间的并行数据线根数（单位 `bit`，如 `128-bit`、`5120-bit`），每根线每次传 `1 bit`。
4. **`÷ 8` 与 `÷ 1e9`（单位换算）**：`1 Byte = 8 bits`，除以 `8.0` 将 `bit/s` 换算为 `Byte/s`；最后除以 `1e9`（$10^9$）按传输带宽的十进制标准换算为 `GB/s`。

* **现代显存调制的进阶说明**：上述 `× 2` 严格对应传统 DDR / HBM 的双沿传输模型；而现代 **GDDR6X（PAM4）** 与 **GDDR7（PAM3）** 采用多电平脉冲幅度调制，等效引脚速率不再简单等于“核心物理时钟 × 2”，更通用的底层算法是 **`等效数据速率 (Gbps) × 总线位宽 / 8`**（详见 [CUDA-进阶专题-GPU硬件参数与理论性能算账.md](CUDA-%E8%BF%9B%E9%98%B6%E4%B8%93%E9%A2%98-GPU%E7%A1%AC%E4%BB%B6%E5%8F%82%E6%95%B0%E4%B8%8E%E7%90%86%E8%AE%BA%E6%80%A7%E8%83%BD%E7%AE%97%E8%B4%A6.md)）。此外，从 CUDA 13.0 起 `cudaDeviceProp` 已移除 `memoryClockRate` 与 `memoryBusWidth` 字段，因此仓库统一改用跨版本兼容的 `cudaDeviceGetAttribute()` 查询。

### 2. DDR、GDDR 与 HBM 有什么区别？

先理清一个易混概念：**DDR** 既指“时钟上下沿双倍传数据”的**传输机制**（HBM 底层同样采用了 DDR 机制），也常用来代指主板内存条形态。讨论 CPU 内存与 GPU 显存架构区别时，本质上是两条硬件路线之争——在公式 $\text{带宽} = \text{单线速率} \times \text{位宽} / 8$ 中，**一个拼“单线超高频”，一个拼“几千条并行车道”**：

| 对比维度 | DDR（系统主内存） | GDDR（消费级 GPU 显存，如 RTX 5060 Ti） | HBM（算力卡显存，如 H100 SXM5） |
| :--- | :--- | :--- | :--- |
| **物理封装形式** | 2D 内存条插槽，走主板长线路 | 2D 颗粒绕 GPU **平铺焊在 PCB 板上** | 多层 DRAM **3D 垂直堆叠** + TSV 硅通孔 + 硅中介层紧贴 GPU |
| **核心提速思路** | 通用、低成本、大容量可扩展 | PCB 布线面积受限，靠**拉高单线速率**提带宽 | 硅片级高密度走线，靠**超宽并行位宽**碾压 |
| **典型总线位宽** | 较窄（通常 64-bit / 通道） | 较窄（如 **128-bit**） | 极宽（如 **5120-bit**，多出 40 倍） |
| **典型单线速率** | 较低 | 极高（GDDR7 达 **28 Gbps/pin**） | 温和（HBM3 约 **5.24 Gbps/pin**） |
| **理论总带宽** | 数十 ~ 百余 GB/s | **448 GB/s**（$28 \times 128 / 8$） | **3,350 GB/s**（约 **7.5×**） |
| **能效比与成本** | 成本最低 | 高频长走线功耗与发热较高，性价比好、易量产 | 走线仅毫米级、低频省电；但先进封装（如 CoWoS）成本极高 |

* **为什么 GDDR 不直接做成 5120-bit 位宽？** GDDR 颗粒平铺焊在普通 PCB 电路板上，受限于芯片周长与 PCB 布线密度，很难拉出几千条等长信号线，只能硬拉单线频率来凑带宽，代价是功耗与发热攀升。
* **HBM 为何专为 AI 算力卡而生？** HBM 通过 3D 垂直堆叠与硅中介层把显存与 GPU 距离缩至毫米级，轻松做到数千 bit 位宽且工作在低频低压下，能效比极高，专门喂饱大模型训练与推理这类极度受限于显存带宽（Memory-Bound）的负载。


