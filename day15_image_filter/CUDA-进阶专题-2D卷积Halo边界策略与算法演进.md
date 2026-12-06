# CUDA 进阶专题：2D 卷积 Halo 边界策略与算法演进

> **前置基础**：朴素 2D 高斯模糊、`__constant__` 常量内存与 Sobel 基础见 [./README.md](./README.md)。本文深入 Shared Memory Halo 两种加载架构、可分离卷积带宽博弈，以及深度学习时代 Im2Col+GEMM、Winograd 与 cuDNN Implicit GEMM 的演进。

---

## 1. Shared Memory Halo 两种加载架构

核大小 $K = 2R + 1$、输出 Tile 为 $T_o \times T_o$ 时，需加载含光环区（Halo）的输入 $T_i \times T_i$（$T_i = T_o + 2R$），将全局访存放大系数从 $K^2$ 压至 $(T_i / T_o)^2$：

```
策略 A：输入对齐 (Block = Ti×Ti)          策略 B：输出对齐 (Block = To×To)
+--+--------------+--+                    +--+--------------+--+
|H |   Halo (R)   |H | ← 计算期空闲       |H |   Halo (R)   |H | ← 内部线程循环协作加载
+--+--------------+--+                    +--+--------------+--+
|H | Output To×To |H | ← 加载+计算        |H | Output To×To |H | ← 100% 线程参与计算
+--+--------------+--+                    +--+--------------+--+
```

| 维度 | 策略 A：输入对齐 ($T_i \times T_i$) | 策略 B：输出对齐 Multi-Load ($T_o \times T_o$) |
|---|---|---|
| 计算期线程利用率 | 仅 $(T_o/T_i)^2$（如 $16/20 \Rightarrow 64\%$） | **100% 满载** |
| Warp 对齐与合并 | $T_i=20$ 非 32 倍数，存在边缘发散 | $T_o=16/32$ 严格对齐 Warp，合并极佳 |
| 核尺寸扩展性 | $K$ 变大极易撞 1024 线程/Block 上限 | 任意 $K$ 仅增加加载轮次 |

### 策略 B 展平协作加载模板（消除分支 + 100% 合并）

```cpp
template <int BW, int BH, int R>
__global__ void conv2d_halo_loop(const float* __restrict__ in, float* __restrict__ out, int W, int H) {
    constexpr int TW = BW + 2 * R, TH = BH + 2 * R;
    __shared__ float smem[TH][TW + 1]; // +1 Padding 消除列访问 Bank Conflict
    int bx = blockIdx.x * BW - R, by = blockIdx.y * BH - R;
    int tid = threadIdx.y * BW + threadIdx.x;

    for (int i = tid; i < TW * TH; i += BW * BH) {
        int sy = i / TW, sx = i % TW;
        int gx = min(max(bx + sx, 0), W - 1), gy = min(max(by + sy, 0), H - 1);
        smem[sy][sx] = in[gy * W + gx];
    }
    __syncthreads();

    int ox = blockIdx.x * BW + threadIdx.x, oy = blockIdx.y * BH + threadIdx.y;
    if (ox < W && oy < H) {
        float sum = 0.0f;
        #pragma unroll
        for (int dy = 0; dy < 2 * R + 1; ++dy)
            #pragma unroll
            for (int dx = 0; dx < 2 * R + 1; ++dx)
                sum += smem[threadIdx.y + dy][threadIdx.x + dx] * c_kernel[dy][dx];
        out[oy * W + ox] = sum;
    }
}
```

---

## 2. 可分离卷积（$O(K^2) \to O(2K)$）的带宽博弈

秩 1 卷积核（高斯、Sobel、均值）可拆为水平 1D + 垂直 1D 两趟，乘加数从 $K^2$ 降至 $2K$。但拆分多出 **1 写 + 1 读中间图像** 的全局流量：
- **$K = 3$**：算术强度极低、纯 Memory-Bound，拆两趟反而可能更慢；
- **$K \ge 5$**：计算降幅碾压额外流量。垂直 Pass 应令相邻线程沿 X 连续排布（如 `32x8` Block + 每线程沿 Y 算 8 个像素），同时保合并与摊薄上下 Halo。

---

## 3. 深度学习卷积演进：Im2Col vs Winograd vs Implicit GEMM

CNN 卷积 `[N, C_in, H, W] * [C_out, C_in, K, K]` 算术强度高，核心目标是 **喂饱 Tensor Core**：

```
Direct Conv ──► Im2Col + GEMM ──► Implicit GEMM (cuDNN/CUTLASS, 零展开显存 + Tensor Core 主力)
                     │
                     ▼
           Winograd F(2x2, 3x3) / F(4x4, 3x3) (线性变换将 3x3 乘法压低 2.25x~4x)
```

| 算法 | 乘加量 | 额外显存 | 工程定位与局限 |
|---|---|---|---|
| **Im2Col + GEMM** | $1.0\times$ | **$O(NHWC_{in}K^2)$（极高）** | 通用但大分辨率爆显存且展开吃满带宽 |
| **Implicit GEMM** | $1.0\times$ | **0** | **现代主力**：加载 Tile 到片内时实时算滑窗坐标，配 NHWC 跑满 Tensor Core |
| **Winograd $F(m,r)$** | 降 **2.25x~4x** | 变换域缓冲 | 专精 `stride=1` 小核（3×3）；**$m$ 越大数值误差越大**（FP16 下 $F(6,3)$ 易失真） |
| **FFT Conv** | $O(\log(HW))$ | 频谱缓冲 | 仅大核（$K \ge 11$）且大通道占优 |

---

## 4. Profiling 指标、工程坑与面试追问

- **NCU 核心指标**：看 `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` 排查 Bank Conflict；看 `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` 验证 Halo 加载合并率。
- **高频坑**：① `TW` 恰好为 32 倍数引发纵读 32-way Bank Conflict（`TW + 1` 解决）；② Ampere/Hopper 上 $3\times 3$ 单通道滤波因 L1 缓存增大（128~256KB），直接 `__ldg` 有时比 Shared Memory 更快；③ CNN 用 NCHW 而非 **NHWC** 会阻止 Tensor Core 沿通道向量化加载，损失 1.5x~3x 性能。

### 面试深挖 Q&A
- **Q1：Implicit GEMM 与 Im2Col+cuBLAS 算力相同，为什么快得多？**
  A：Im2Col 必须把放大 $K^2$ 倍的中间矩阵写回再读出全局显存；Implicit GEMM 在寄存器中实时做坐标映射（延迟被 MMA 隐藏），全局显存流量锐减 $K^2$ 倍。
- **Q2：为什么 Thread Coarsening（每线程算多个输出像素）能进一步加速 Halo 卷积？**
  A：扩大单 Block 覆盖的输出 Tile $T_o$ 直接降低了 Halo 占比 $(T_o+2R)^2/T_o^2$，减少跨块重复读，并提升寄存器指令级并行（ILP）。
- **Q3：Depthwise Convolution 为什么在 GPU 上难跑满峰值算力？**
  A：通道间无累加，退化为普通 2D 滤波，算术强度极低且无法利用 Tensor Core，严格受限于显存带宽。

---

**关联学习**：[Day 06 Tiled MatMul](../day06_tiled_matmul/README.md) · [Day 11 Constant & Texture](../day11_constant_texture/README.md) · [Day 13 cuBLAS](../day13_cublas/README.md) · [Day 23 OpenCV CUDA](../day23_opencv_cuda/README.md)
