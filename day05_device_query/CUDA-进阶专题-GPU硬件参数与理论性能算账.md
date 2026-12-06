# CUDA 进阶专题：GPU 硬件参数解剖与理论性能算账

> **本篇定位**：[Day 05 README](./README.md) 展示了如何用 `cudaGetDeviceProperties` 打印基础设备参数并跑通带宽测试；本专题进一步深入硬件算力与带宽的精确算账公式、营销参数陷阱（Dense vs Sparse、GDDR7 PAM3 频率误区），并以本机 **RTX 5060 Ti (`sm_120`)** 与数据中心标杆 **H100 SXM5 (`sm_90`)** 为例，手算 **Roofline 拐点（Ridge Point）**，建立写算子前先算理论天花板的工程习惯。  
> **关联阅读**：[Day 05 README](./README.md) · [Day 06 GEMM 优化七重境界](../day06_tiled_matmul/CUDA-专题-GEMM性能优化七重境界.md) · [Day 07 缓存行与扇区剖析](../day07_coalesced_access/CUDA-进阶专题-L1-L2缓存行与32B扇区访存剖析.md) · [Day 35 Nsight 性能剖析](../day35_nsight_profiling/README.md)

---

## 一、核心硬件参数与精确计算公式

阅读一张 GPU 的白皮书或 `device_query` 输出时，最核心的是两个天花板：**峰值算力（Compute Ceiling）**与**峰值显存带宽（Memory Bandwidth Ceiling）**。

### 1. 峰值 FP32 算力（CUDA Core）

$$\text{Peak FP32 (FLOP/s)} = N_{\text{SM}} \times N_{\text{FP32/SM}} \times 2_{\text{FMA}} \times f_{\text{boost}}$$

- **$N_{\text{FP32/SM}}$**：从 Ampere（`sm_86`）、Ada（`sm_89`）、Hopper（`sm_90`）到 Blackwell（`sm_100/120`），单个 SM 内均包含 4 个 Processing Block（Sub-Partition），每个 Sub-Partition 含 32 个 FP32 CUDA Core，共计 **128 个 FP32 核心/SM**（注：A100 `sm_80` 为每 SM 64 个 FP32 + 32 个 FP64）。
- **$\times 2_{\text{FMA}}$**：每条 `FFMA`（Fused Multiply-Add，`d = a * b + c`）指令在一个时钟周期内同时完成 1 次乘法 + 1 次加法，计为 **2 FLOPs**。
- **频率陷阱**：`prop.clockRate` 在 CUDA 13 中已废弃（建议改用 `cudaDeviceGetAttribute(&val, cudaDevAttrClockRate, dev)` 或 `nvidia-smi -q -d CLOCK`），且 GPU 实际满载频率受功耗墙（TDP）和温度动态 Boost 影响，实测算账应以**稳态负载实测频率**为准。

### 2. 峰值显存带宽（GDDR7 vs HBM3 误区纠正）

$$\text{Peak Bandwidth (GB/s)} = \frac{\text{Effective Pin Data Rate (GT/s)} \times \text{Bus Width (bits)}}{8}$$

> **经典踩坑警告**：许多老教程写 `2 * memoryClockRate * busWidth / 8`，这对 DDR/HBM（每时钟周期上下沿各传 1 次，2x）成立；但 **GDDR6X 使用 PAM4、GDDR7 使用 PAM3 脉冲幅度调制**，等效数据速率（如 28 Gbps/pin）不再简单等于“核心内存时钟 × 2”！CUDA 13 已移除 `cudaDeviceProp::memoryClockRate` 字段，工程上应直接依据显存颗粒的**等效速率（Gbps）× 位宽 / 8** 核算。

### 3. Tensor Core 峰值算力与“2:4 稀疏营销陷阱”

$$\text{Peak TC (FLOP/s)} = N_{\text{SM}} \times \text{FLOPs}_{\text{TC/SM/cycle}} \times f_{\text{boost}}$$

- **Dense vs 2:4 Structured Sparsity**：NVIDIA 规格书首页常标注“带星号”的最高 TFLOPS（例如 H100 FP16 标注 1979 TFLOPS*），该数字启用了 **2:4 结构化稀疏**（每 4 个权重至少 2 个为 0），算力直接翻倍；而常规稠密 GEMM/Attention 只能拿到 **Dense 算力（减半值，即 989.5 TFLOPS）**！算账时务必确认是 Dense 还是 Sparse。

---

## 二、实战算账：RTX 5060 Ti (`sm_120`) vs H100 SXM5 (`sm_90`)

将上述公式代入两张极具代表性的 GPU（消费级 Blackwell 与数据中心 Hopper）：

| 核心规格与算账指标 | RTX 5060 Ti (Blackwell `sm_120`) | H100 SXM5 (Hopper `sm_90`) | 工程解读 |
| :--- | :---: | :---: | :--- |
| **SM 数量 ($N_{\text{SM}}$)** | 36 SMs | 132 SMs | H100 SM 规模约 3.67× |
| **Boost 频率 ($f_{\text{boost}}$)** | ~2.57 GHz | ~1.98 GHz (TC ~1.83 GHz) | 消费卡频率更高 |
| **显存规格与位宽** | GDDR7, 128-bit, 28 Gbps | HBM3, 5120-bit, ~5.24 Gbps | HBM 靠超宽总线碾压 |
| **理论显存带宽** | $28 \times 128 / 8 =$ **448 GB/s** | **3,350 GB/s** (3.35 TB/s) | 显存带宽差 **7.5×** |
| **FP32 峰值 (CUDA Core)** | $36 \times 128 \times 2 \times 2.57 \approx$ **23.7 TFLOPS** | $132 \times 128 \times 2 \times 1.98 \approx$ **66.9 TFLOPS** | FP32 算力差 ~2.8× |
| **FP16/BF16 Tensor Core (Dense)** | **~94.8 TFLOPS** (FP16 累加) / ~47.4 (FP32 累加) | **989.5 TFLOPS** (FP32 累加) | 消费卡 FP32 累加常减半，需警惕 |
| **FP8 Tensor Core (Dense)** | **~189.6 TFLOPS** | **1,979 TFLOPS** | 精度减半，吞吐翻倍 |
| **FP32 Roofline 拐点** | $23700 / 448 \approx$ **52.9 FLOP/Byte** | $66900 / 3350 \approx$ **20.0 FLOP/Byte** | 见下节 Roofline 分析 |
| **FP16 TC (Dense) 拐点** | $94800 / 448 \approx$ **211.6 FLOP/Byte** | $989500 / 3350 \approx$ **295.4 FLOP/Byte** | **现代算力远超显存供给！** |

---

## 三、Roofline 模型与算术强度（Arithmetic Intensity）

**算术强度 $I$** 定义为算子每搬运 1 字节全局显存所执行的浮点运算次数：

$$I = \frac{\text{Total FLOPs}}{\text{Total Global Memory Bytes Transferred}} \quad (\text{FLOP/Byte})$$

实际可达性能受限于**显存屋檐（斜线）**与**算力屋顶（水平线）**的较小值：

$$\text{Attainable Performance} = \min\Big(\text{Peak FLOP/s},\;\; I \times \text{Peak Bandwidth}\Big)$$

两条线的交点即**拐点（Ridge Point）**：$I_{\text{ridge}} = \frac{\text{Peak FLOP/s}}{\text{Peak Bandwidth}}$。

```text
性能 (TFLOPS, 对数坐标)
  ▲
  │                                  ┌─────────────────── 算力屋顶 (Compute-Bound)
  │                             ╱────┤  FP16 Tensor Core (H100: 989.5 TFLOPS)
  │                          ╱  │    │  代表算子：大矩阵 GEMM / Prefill Attention
  │                       ╱     │    └───────────────────
  │     显存屋檐         ╱      │
  │  (Memory-Bound)   ╱  ┌──────┼──────────────────────── FP32 屋顶 (66.9 TFLOPS)
  │                 ╱    │      │
  │               ╱      │      │
  │             ╱        │      │
  └───────────┴──────────┴──────┴────────────────────────► 算术强度 I (FLOP/Byte)
           0.25        20.0   295.4
        (VectorAdd)  (FP32拐点) (TC拐点)
```

### 典型算子的 Roofline 落点与优化方向

| 典型算子 | 算术强度 $I$ (FP16/FP32) | 瓶颈类型 | 唯一正确的优化方向 |
| :--- | :---: | :---: | :--- |
| **Vector Add / ReLU / Layernorm** | 0.08 ~ 1.0 FLOP/B | **极度 Memory-Bound** | **算子融合（Kernel Fusion）** 减少显存往返（见 [Day 54](../day54_fused_inference/CUDA-专题3-算子融合（Kernel%20Fusion）实战案例.md)） + 合并/向量化访存 |
| **LLM Decode 阶段 GEMV (Batch=1)** | ~1.0 FLOP/B（FP16 权重 2B 做 2 FLOP） | **极度 Memory-Bound** | 权重量化（INT4/FP8 压缩字节数）、增大 Batch Size（Batch=256 时 $I \to 256$ 才逼近拐点） |
| **大尺寸 GEMM ($M=N=K=4096$)** | $\frac{2N^3}{2(3N^2)} = \frac{N}{3} \approx$ **1365 FLOP/B** | **Compute-Bound** | 压榨 Tensor Core、指令调度与寄存器分块（见 [Day 06 GEMM 专题](../day06_tiled_matmul/CUDA-专题-GEMM性能优化七重境界.md)） |

---

## 四、用 Nsight Compute (`ncu`) 一键验证 Roofline

算完理论账后，绝不要靠猜，直接用 `ncu` 采集 **Speed of Light (SOL)** 与 Roofline 坐标：

```bash
# 采集 Roofline 与核心吞吐百分比（SM Compute Throughput vs Memory Throughput）
ncu --set roofline --kernel-name regex:my_kernel ./app

# 轻量级快速定位瓶颈（只看 Compute % 和 Memory %）
ncu --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed ./app
```

- **Compute < 30% 且 Memory > 70%**：典型 **Memory-Bound**，优化计算指令毫无意义，应专注提升合并度、向量化（`float4`）、Shared Memory 复用或算子融合。
- **Compute > 75% 且 Memory < 40%**：典型 **Compute-Bound**，应关注指令级并行（ILP）、Tensor Core 利用率与消除 Warp 发散。
- **Compute < 40% 且 Memory < 40%**：**Latency-Bound（延迟受限）**，极可能是 Occupancy 过低、Grid 规模太小喂不饱所有 SM，或存在频繁同步/Warp Stall，应立即检查 [Day 08 Occupancy](../day08_occupancy/CUDA-专题-寄存器分配与Occupancy深度权衡.md) 与 Stall 分布。
