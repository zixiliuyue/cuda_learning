# CUDA 核心专题：GEMM 性能优化七重境界

> **本篇定位**：[Day 06 README](./README.md) 已经完成了 16×16 基础 Shared Memory Tiling 与两处 `__syncthreads()` 的入门实现。但在现代 GPU 上，基础 Tiling 的实测性能往往不及 `cuBLAS` 的 **10%**！本专题沿着 SGEMM 的七重优化阶梯逐层拆解，**重点攻克 Thread Coarsening（1D/2D 寄存器分块）的算术强度与访存算账**，打通从手写 Kernel 到 Tensor Core / CUTLASS 的完整脉络。  
> **分工与交叉引用**：关于 Shared Memory 32-Bank 冲突与 Padding/Swizzle 细节，请参阅 [Day 04 共享内存与银行冲突专题](../day04_matrix_transpose/CUDA-专题1-共享内存与银行冲突（Bank%20Conflict）.md)；关于 `cp.async` 异步拷贝与多级双缓冲流水线，请参阅 [Day 91 双缓冲流水线专题](../day91_tensor_core_wmma/CUDA-专题2-双缓冲流水线实战（CUDA与Ascend%20C）.md)；关于硬件 Roofline 算账，请参阅 [Day 05 理论性能算账](../day05_device_query/CUDA-进阶专题-GPU硬件参数与理论性能算账.md)。

---

## 一、七重境界全景总览（以 $M=N=K=4096$ FP32 SGEMM 为例）

衡量 GEMM 优化是否触及本质，不能只看 Global Memory 访存量，必须同时盯住 **Global 算术强度**、**Shared Memory 访存与 FMA 之比（LDS:FFMA）** 以及 **指令发射效率**：

| 优化境界 | 核心技术 | Global AI (FLOP/B) | 每 FMA 需 `LDS` 次数 | 主要瓶颈转移 | 相对 cuBLAS 量级 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **第一重** | Naive GEMM | 0.25 | 0 (全走 Global) | Global DRAM 带宽卡死 | ~1% – 3% |
| **第二重** | Shared Memory Tiling ($32\times 32$) | 8.0 | **2.0 次** | **Shared Memory 带宽与发射槽位卡死** | ~8% – 15% |
| **第三重** | 1D 线程粗化（Register Tiling $T_M=8$） | ~16.0 | **1.125 次** | 仍需每 FMA 读 1 次 `As` | ~25% – 35% |
| **第四重** | **2D 线程粗化（外积寄存器分块 $8\times 8$）** | **32.0** | **0.25 次** | 越过 FP32 拐点，转向 `LDS` 宽指令与 Bank 冲突 | **~55% – 70%** |
| **第五重** | `float4` 向量化 (`LDG.128`/`LDS.128`) + `As` 转置 | 32.0 | **0.0625 次** (`LDS.128`) | 全球显存延迟暴露（缺乏流水线掩盖） | ~75% – 85% |
| **第六重** | Warp Tiling + 双缓冲 / `cp.async` 多级流水线 | 32.0+ | 0.0625 次 | 逼近 SIMT FP32 理论天花板 | **~90% – 98%** |
| **第七重** | Tensor Core (`mma`/`wgmma`) + CUTLASS/CuTe | 64.0+ | 硬件矩阵单元直喂 | 突破 SIMT 算力墙（10× 以上跃迁） | 100%+ (FP16/BF16/FP8) |

---

## 二、为什么基础 Shared Memory Tiling（第二重）依然慢得惊人？

假设我们在 [Day 06](./README.md) 中把 `TILE_WIDTH` 调到 32，每个线程算 1 个输出元素 `C[row][col]`：

```cpp
for (int k = 0; k < 32; ++k) {
    sum += As[ty][k] * Bs[k][tx];   // 每次循环：2 次 LDS (读共享内存) + 1 次 FFMA (浮点乘加)
}
```

我们来做一笔残酷的硬件账：
1. **Global Memory 账**：一个 $32\times 32$ Block 加载 $32\times 32$ 的 A Tile 和 $32\times 32$ 的 B Tile，共搬运 $2 \times 32^2 \times 4 = 8192\text{ B}$；完成 $2 \times 32^3 = 65536\text{ FLOPs}$。此时 Global 算术强度提升至 $65536 / 8192 = \mathbf{8.0\text{ FLOP/Byte}}$——对照 [Day 05 算账](../day05_device_query/CUDA-进阶专题-GPU硬件参数与理论性能算账.md)，在 RTX 5060 Ti（FP32 拐点 52.9）和 H100（FP32 拐点 20.0）上，**8.0 FLOP/B 依然远低于拐点，连显存瓶颈都没彻底摆脱！**
2. **Shared Memory（LSU 发射单元）账**：更致命的是，SM 内部每周期能发射的 `LDS`（Load Shared）指令吞吐远低于 `FFMA`（约 1:4 甚至更低）。基础 Tiling 每执行 **1 条 `FFMA`** 竟然需要配 **2 条 `LDS`**！导致大量 Warp 长期卡在 `Stall MIO Throttle`（共享内存管线拥堵），FP32 计算单元大部分周期在空转。

**破局之道只有一个**：再往下引入一层更快的片上存储——**寄存器分块（Register Tiling / Thread Coarsening）**，让每个线程独自承担一块输出子矩阵，把共享内存里读出的数据在寄存器里复用 $T_M \times T_N$ 倍！

---

## 三、第三重 → 第四重核心深挖：2D 线程粗化与外积寄存器分块

### 3.1 三级分块层级（Block Tile → Thread Tile）

设定典型的高性能配置：
- **Block Tile**：$B_M = 128,\; B_N = 128,\; B_K = 8$
- **Thread Micro-Tile**：每个线程负责计算 $T_M = 8,\; T_N = 8$ 共 **64 个**输出元素 `C`
- **Block 内线程数**：$(B_M / T_M) \times (B_N / T_N) = 16 \times 16 = \mathbf{256\text{ 个线程}}$

```text
         B Tile (BK=8 × BN=128) in Shared Memory
        ┌─────────────────────────────────────────┐
     k  │  ... [ regB[0..7] ] ...                 │  ◀── 某线程每轮 K 仅读 TN=8 个元素进寄存器
        └─────────────────────────────────────────┘
                            │
  A Tile (BM=128 × BK=8)    │ (外积 Outer Product: 8×1 ⊗ 1×8 = 64 次 FMA!)
    ┌─────┐                 ▼
    │  k  │        ┌─────────────────┐
    │ [r] │        │  accum[8][8]    │  ◀── 64 个 FP32 累加器常驻单线程寄存器！
    │ [e] │ ─────► │  (纯寄存器计算,  │      零 Global 访问，零 Shared 访问
    │ [g] │        │   零内存停顿)    │
    │ [A] │        └─────────────────┘
    └─────┘
```

### 3.2 算术强度与存储吞吐精确算账

让我们用通用参数 $(B_M, B_N, B_K, T_M, T_N)$ 推导每一层的收益：

1. **Global Memory 算术强度**（每步 $K$ 搬运 $B_M B_K + B_K B_N$ 个 `float`，完成 $2 B_M B_N B_K$ 次 FLOPs）：
   $$I_{\text{Global}} = \frac{2 B_M B_N B_K}{4 (B_M B_K + B_K B_N)} = \frac{B_M B_N}{2 (B_M + B_N)} \quad (\text{FLOP/Byte})$$
   代入 $B_M = B_N = 128$：
   $$I_{\text{Global}} = \frac{128 \times 128}{2 \times 256} = \mathbf{32.0\text{ FLOP/Byte}}$$
   - 相比 $32\times 32$ 基础 Tiling，**Global 流量直接砍掉 4 倍**！在 H100 上已越过 FP32 拐点（20.0），正式进入 **Compute-Bound** 区间。
   - 注意公式中 $B_K$ 竟然消掉了！增大 $B_K$ 并不提升 Global 算术强度，但会线性消耗 Shared Memory（$4(B_M+B_N)B_K$ 字节）；因此 SGEMM 常取较小 $B_K=8$ 或 $16$，把宝贵的 Shared Memory 留给更大的 $B_M, B_N$ 和双缓冲。

2. **Shared Memory → Register 算术强度（为什么 2D 远胜 1D？）**：
   - **1D 分块（$T_M=8, T_N=1$）**：每步 $k$ 需读 `As` 8 次 + `Bs` 1 次 = **9 次 `LDS`**，做 8 次 FMA $\Rightarrow$ `LDS:FFMA = 1.125:1`。
   - **2D 外积分块（$T_M=8, T_N=8$）**：每步 $k$ 仅读 `regA[0..7]`（8 次）+ `regB[0..7]`（8 次）= **16 次 `LDS`**，却驱动 $8 \times 8 = \mathbf{64\text{ 次 FFMA}}$！
   $$\frac{\text{LDS 次数}}{\text{FFMA 次数}} = \frac{T_M + T_N}{T_M \cdot T_N} = \frac{1}{T_N} + \frac{1}{T_M} = \frac{16}{64} = \mathbf{0.25}$$
   - Shared Memory 访存压力骤降 **8 倍**（从 2.0 降至 0.25），彻底解放 LSU 管线！

3. **单线程寄存器开销核算**：
   - `accum[8][8]` = 64 个寄存器；
   - `regA[8]` + `regB[8]` = 16 个寄存器（若做寄存器级预取双缓冲则需 32 个）；
   - 地址指针与循环变量 ≈ 20 个寄存器；
   - **总计 ≈ 100 ~ 120 寄存器/线程**。虽然单 SM Occupancy 会降到 25%~33%（2~3 个 Block/SM），但由于每线程内部有 64 条高度独立的 `FFMA`（极高 ILP），不仅完全隐藏了 4 周期 FMA 延迟，还避免了寄存器溢出（详见 [Day 08 Volkov 原理](../day08_occupancy/CUDA-专题-寄存器分配与Occupancy深度权衡.md)）！

### 3.3 核心外积计算骨架（结合第五重 `float4` 与 `As` 转置）

下面展示第四、五重融合后的核心片上计算结构（省略边界判断以突出主干）：

```cpp
template <int BM = 128, int BN = 128, int BK = 8, int TM = 8, int TN = 8>
__global__ void sgemm_2d_reg_tile_vec4(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K) {
    // 关键优化（第五重）：将 A 转置存入 Shared Memory -> As[BK][BM]
    // 如此沿 M 方向读取 regA[0..7] 时地址完全连续，可直接发射两条 LDS.128 (float4)！
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x; // 0..255
    const int ty  = threadIdx.y; // 0..15
    const int tx  = threadIdx.x; // 0..15

    float accum[TM][TN] = {0.0f};
    float regA[TM];
    float regB[TN];

    // 256 线程协作搬运 Global -> Shared：
    // A Tile: BM*BK = 128*8 = 1024 floats = 256 个 float4 -> 每线程恰好搬 1 个 float4！
    // B Tile: BK*BN = 8*128 = 1024 floats = 256 个 float4 -> 每线程恰好搬 1 个 float4！
    const int a_row = tid / 2, a_col = (tid % 2) * 4;       // A 每行 8 float = 2 个 float4
    const int b_row = tid / 32, b_col = (tid % 32) * 4;     // B 每行 128 float = 32 个 float4

    for (int bk = 0; bk < K; bk += BK) {
        // 1. 向量化 LDG.128 读取 A，标量转置写入 As[k][m]
        float4 tmpA = reinterpret_cast<const float4*>(
            &A[(blockIdx.y * BM + a_row) * K + (bk + a_col)])[0];
        As[a_col + 0][a_row] = tmpA.x;
        As[a_col + 1][a_row] = tmpA.y;
        As[a_col + 2][a_row] = tmpA.z;
        As[a_col + 3][a_row] = tmpA.w;

        // 2. 向量化 LDG.128 读取 B，向量化 STS.128 直接写入 Bs[k][n]
        reinterpret_cast<float4*>(&Bs[b_row][b_col])[0] =
            reinterpret_cast<const float4*>(
                &B[(bk + b_row) * N + (blockIdx.x * BN + b_col)])[0];

        __syncthreads();

        // 3. 寄存器外积微核：每个 k 仅需 4 条 LDS.128 喂饱 64 条 FFMA！
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            // 连续读取 8 个 float -> 编译器生成 2 条 LDS.128
            *reinterpret_cast<float4*>(&regA[0]) = *reinterpret_cast<float4*>(&As[k][ty * TM + 0]);
            *reinterpret_cast<float4*>(&regA[4]) = *reinterpret_cast<float4*>(&As[k][ty * TM + 4]);
            *reinterpret_cast<float4*>(&regB[0]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN + 0]);
            *reinterpret_cast<float4*>(&regB[4]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN + 4]);

            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    accum[m][n] = fmaf(regA[m], regB[n], accum[m][n]);
                }
            }
        }
        __syncthreads();
    }

    // 4. 向量化 STG.128 写回 C（每行 8 个 float 拆为 2 次 float4 写回）
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float* c_ptr = &C[(blockIdx.y * BM + ty * TM + m) * N + (blockIdx.x * BN + tx * TN)];
        *reinterpret_cast<float4*>(c_ptr + 0) = *reinterpret_cast<float4*>(&accum[m][0]);
        *reinterpret_cast<float4*>(c_ptr + 4) = *reinterpret_cast<float4*>(&accum[m][4]);
    }
}
```

---

## 四、第五重：向量化宽度与 Bank-Free 布局协同

仅靠 2D 寄存器分块还不够，若直接按 `As[BM][BK]` 存放，读取 `regA[0..7]` 是跨步为 `BK` 的 8 次标量 `LDS.32`——不仅发射指令数是 `LDS.128` 的 4 倍，而且在 `BK=8` 时相邻线程极易撞上同一 Bank！

1. **转置 `As[BK][BM]`**：将 `LDS` 方向统一变为行连续，使 `regA` 与 `regB` 全部吃满 128-bit 宽指令（`LDS.128`），每 64 次 FMA 仅发射 **4 条 `LDS.128`**（比例降至 **1:16**）。
2. **消除 `LDS.128` 4-Way Bank Conflict**：在 `float4` 宽读取下，一次 128-bit 访问跨越 4 个连续 Bank；若一个 Warp 内 32 线程按 `tx * 8` 步长读取，同一 Warp 的偶数线程会集中冲突。解决办法是在共享内存行尾加 Padding（如 `As[BK][BM + 4]`，保持 16 字节对齐）或使用 **XOR Swizzle** 映射（详细 Bank 推导见 [Day 04 专题](../day04_matrix_transpose/CUDA-专题1-共享内存与银行冲突（Bank%20Conflict）.md)），再结合下面第六重的 **Warp Tiling** 错开线程排布。

---

## 五、第六重 → 第七重：走向工业级库（双缓冲与 Tensor Core 接力）

### 第六重：Warp Tiling 与多级双缓冲流水线

1. **Warp Tiling（中间层）**：在 Block Tile ($128\times 128$) 与 Thread Tile ($8\times 8$) 之间插入 **Warp Tile**（例如 $W_M = 64,\; W_N = 32$，8 个 Warp 各管一块）。这样同一个 Warp 的 32 个线程在空间上紧聚成 $4\times 8$ 或 $8\times 4$ 矩形，不仅让 `Bs`/`As` 读取高度触发 **Shared Memory Broadcast（广播无冲突）**，还大幅提升寄存器读取复用与写回 `C` 的合并效率。
2. **双缓冲与异步流水线**：上面代码在每次循环中存在串行停顿：`LDG -> STS -> __syncthreads() -> LDS/FFMA -> __syncthreads()`。在等待 Global Memory 返回的几百个周期里，FMA 单元完全空闲！通过开辟两份 Shared Memory（`As[2][BK][BM]`）和两份寄存器（`regA[2][TM]`），在第 `k` 轮计算的同时异步预取第 `k+1` 轮数据——在 Ampere+ 上更可直接用 `cp.async` 绕过寄存器直达共享内存，详见 **[Day 91 双缓冲流水线实战](../day91_tensor_core_wmma/CUDA-专题2-双缓冲流水线实战（CUDA与Ascend%20C）.md)**。

### 第七重：Tensor Core 与 CUTLASS / CuTe 接力

即使把 FP32 SIMT SGEMM 压榨到 98% cuBLAS，它依然受限于 CUDA Core 天花板（例如 H100 上仅 67 TFLOPS）。现代深度学习全面转向 **FP16 / BF16 / TF32 / FP8 / FP4 Tensor Core**：
- 单条 `mma.sync.aligned.m16n8k16`（Ampere/Ada）或 Hopper 异步线程组指令 **`wgmma.mma_async.m64n256k16`** 可在一个指令周期内由硬件矩阵阵列吞吐数千次乘加，配合 **TMA（Tensor Memory Accelerator）** 硬件地址生成，彻底解放标量 ALU。
- 手写底层 PTX 极易出错且难以跨代维护，工业界通过 **CUTLASS / CuTe**（见 [Day 83 CUTLASS](../day83_cutlass/README.md) 与 [Day 91 WMMA/Tensor Core](../day91_tensor_core_wmma/README.md)）以代数 `Layout` 统一抽象 Global→SMEM→Register→MMA 的 Swizzle 与流水线调度。

---

## 六、`ncu` 性能诊断对照表（GEMM 调优必看）

当你手写的 GEMM 跑不满算力时，用 `ncu --set full` 对号入座：

| `ncu` 异常指标 | 根因定位 | 对应优化手段 |
| :--- | :--- | :--- |
| `Memory Throughput > 80%`, `Compute < 30%` | Block Tile 太小，Global AI 低于 Roofline 拐点 | 增大 $B_M, B_N$（如 $128\times 128$），启用 2D 寄存器分块 |
| `Stall Long Scoreboard` 占比最高 (>40%) | 等待 `LDG` 全局显存数据返回 | 开启双缓冲 / `cp.async` 多级流水线，或检查是否关闭了 `float4` |
| `Stall MIO Throttle` / `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` 高 | `LDS` 指令太密或 Shared Memory 发生 Bank Conflict | 提高 $T_M, T_N$、转置 `As` 用 `LDS.128`、加 Padding / XOR Swizzle |
| `Local Memory` 流量非零 (`spill stores > 0`) | `accum[TM][TN]` 动态索引未展开，或单线程超 255 寄存器 | 给所有内层循环加 `#pragma unroll`，确保数组下标为编译期常量，缩小 $T_M\times T_N$ |
| `FMA Pipe Utilization > 80%` | **SIMT 算力已逼近极限** | 切换 Tensor Core（TF32 / FP16 / FP8） |

> **面试加分金句**：**“GEMM 优化的本质不是单纯用 Shared Memory 减少全局访存，而是通过 Block → Warp → Thread 三级分块层层拉高每一级存储的算术强度，用 2D 外积寄存器分块压低 `LDS:FFMA` 比例，再用多级流水线把片外访存延迟彻底隐藏在计算背后。”**
