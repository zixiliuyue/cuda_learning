# Day 91: Tensor Core (WMMA) 与 `cp.async` 双缓冲矩阵乘

> 🧱 补足原大纲中“标量 CUDA Core Tiling（Day 6）”到“现代 Tensor Core 硬件指令 + 异步流水线（CUTLASS / FlashAttention 核心底座）”之间的实战空白。

## 学习目标

1. **掌握** `nvcuda::wmma` 编程接口（`fragment`、`load_matrix_sync`、`mma_sync`、`store_matrix_sync`）
2. **对比** 普通 CUDA Core FP32 标量分块与 Tensor Core（FP16 输入、FP32 累加）的算力差距
3. **理解** Ampere（`sm_80+`）硬件指令 `cp.async` 如何绕过寄存器直接将全局内存搬入共享内存
4. **实现** 2-stage 共享内存双缓冲软件流水（计算第 $k$ 块的同时异步预取第 $k+1$ 块）

---

## 核心概念

### 1. 为什么 Tensor Core 比标量 CUDA Core 快一个数量级？

- **标量 CUDA Core**：每条指令做 1 次 `fma`（2 FLOP）。
- **Tensor Core（`wmma` / `mma.sync`）**：一个 Warp（32 线程）协同执行一条指令，直接完成一整块 $16 \times 16 \times 16$（或 $16 \times 8 \times 16$）小矩阵的乘累加，硬件级数据复用。

### 2. `cp.async` 双缓冲软件流水（Software Pipelining）

```text
传统单缓冲：  [Load K0] ─▶ [Wait] ─▶ [WMMA K0] ─▶ [Load K1] ─▶ [Wait] ─▶ [WMMA K1]
                                                       ↑ 算力单元干等访存

双缓冲流水：  [Load K0 -> buf0] ─▶ [Wait]
              [Async Load K1 -> buf1]  ∥  [WMMA K0(buf0)]   ← 访存与计算重叠
              [Async Load K2 -> buf0]  ∥  [WMMA K1(buf1)]
```

---

## 编译与运行

```bash
cd day91_tensor_core_wmma
bash build.sh
./build/tensor_core_wmma
```

*(要求：`sm_75` 及以上 NVIDIA GPU 支持 WMMA；`cp.async` 硬件指令在 `sm_80+` 启用，低版本自动条件编译回退同步加载。)*

---

## 验收标准

1. `CUDA Core 标量 Tiled`、`Tensor Core WMMA 基础`、`WMMA + cp.async 双缓冲` 三个 Kernel 均通过与 CPU 参考结果比对（误差 `< 1e-1`）。
2. 在支持 Tensor Core 的真机上，WMMA 版本实测 TFLOPS 应显著高于标量分块基线。

## 动手挑战

1. 在 `gemm_wmma_double_buffer_kernel` 中把单个 Block 从 `1` 个 Warp（`16x16`）扩充为 `4` 个 Warp（`32x32`），增大算术强度、复用更多共享内存数据。
2. 对矩阵规模扩大到 `2048x2048x2048`，用 `ncu` 观察 `sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active` 指标。

---

## 图解与交互演示

> 🎬 **交互式演示 PPT**：[打开 Day 91 Tensor Core WMMA 与 cp.async 双缓冲流水演示](assets/day91_wmma_cpasync_slides.html)（对比单缓冲串行与 `cp.async` 乒乓双缓冲时间轴及 PTX 原语语义）。

