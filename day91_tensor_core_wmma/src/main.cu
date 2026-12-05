/******************************************************************************
 * @file    main.cu
 * @brief   Day 91: Tensor Core (WMMA) 与 cp.async 异步双缓冲矩阵乘实战
 * @details 对比三种 FP16 输入 -> FP32 累加的矩阵乘法 (C = A * B)：
 *            1. CUDA Core 标量共享内存分块 GEMM（基线对照）
 *            2. Tensor Core (nvcuda::wmma) 16x16x16 Warp 级硬件矩阵乘
 *            3. cp.async 双缓冲异步预取 + WMMA 流水线 GEMM（sm_80+ 启用异步拷贝）
 *
 *          核心目的：补齐标量 CUDA Core 到现代 Tensor Core + 异步流水线之间的空白。
 * @note    需要 Turing (sm_75) 及以上架构；cp.async 硬件指令在 Ampere (sm_80+) 生效。
 ******************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include "cuda_utils.h"
#include "math_utils.h"
#include "timer.h"

using namespace nvcuda;

// 矩阵维度需为 16 的倍数以对齐 16x16x16 WMMA 与 16 字节 cp.async 拷贝
#define MAT_M 512
#define MAT_N 512
#define MAT_K 512
#define WMMA_TILE 16
#define SCALAR_TILE 16
#define BENCH_ITERS 20
// FP16 乘法累加存在一定舍入差异，容差相对 FP32 适当放宽
#define WMMA_TOLERANCE 1e-1f

/* ============================================================
 *  设备端辅助：sm_80+ 异步拷贝原语与兼容回退
 * ============================================================ */

/**
 * @brief  从 Global Memory 异步拷贝 16 字节到 Shared Memory（不经过寄存器中转）
 * @details Ampere (sm_80+) 上使用 PTX cp.async.ca.shared.global 直接搬运；
 *          低版本架构回退为普通 int4 128-bit 同步加载，保证跨架构可编译运行。
 */
__device__ __forceinline__ void copy_16b_gmem_to_smem(void* smem_ptr, const void* gmem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<int4*>(smem_ptr) = *reinterpret_cast<const int4*>(gmem_ptr);
#endif
}

/** @brief 提交当前线程发起的异步拷贝组（sm_80+ 生效） */
__device__ __forceinline__ void cp_async_commit()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

/** @brief 等待至多保留 N 个在途异步拷贝组；N=0 表示全部完成（sm_80+ 生效） */
template <int N>
__device__ __forceinline__ void cp_async_wait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
#endif
}

/* ============================================================
 *  Kernel 1: CUDA Core 标量共享内存分块 GEMM（基线）
 * ============================================================ */
__global__ void gemm_scalar_tiled_kernel(const half* __restrict__ A,
                                         const half* __restrict__ B,
                                         float* __restrict__ C,
                                         int M, int N, int K)
{
    __shared__ float sa[SCALAR_TILE][SCALAR_TILE];
    __shared__ float sb[SCALAR_TILE][SCALAR_TILE];

    int row = blockIdx.y * SCALAR_TILE + threadIdx.y;
    int col = blockIdx.x * SCALAR_TILE + threadIdx.x;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += SCALAR_TILE)
    {
        sa[threadIdx.y][threadIdx.x] =
            (row < M && (k0 + threadIdx.x) < K) ? __half2float(A[row * K + k0 + threadIdx.x]) : 0.0f;
        sb[threadIdx.y][threadIdx.x] =
            ((k0 + threadIdx.y) < K && col < N) ? __half2float(B[(k0 + threadIdx.y) * N + col]) : 0.0f;
        __syncthreads();

        for (int k = 0; k < SCALAR_TILE; ++k)
        {
            acc = fmaf(sa[threadIdx.y][k], sb[k][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N)
    {
        C[row * N + col] = acc;
    }
}

/* ============================================================
 *  Kernel 2: Tensor Core WMMA 基础版（每 Warp 计算 16x16 子块）
 * ============================================================ */
__global__ void gemm_wmma_basic_kernel(const half* __restrict__ A,
                                       const half* __restrict__ B,
                                       float* __restrict__ C,
                                       int M, int N, int K)
{
    // Block 组织为 (32, 4)，即每 Block 4 个 Warp 沿 N 方向并排计算 4 个 16x16 块
    int warp_m = blockIdx.y * WMMA_TILE;
    int warp_n = (blockIdx.x * blockDim.y + threadIdx.y) * WMMA_TILE;
    if (warp_m >= M || warp_n >= N)
    {
        return;
    }

    wmma::fragment<wmma::matrix_a, WMMA_TILE, WMMA_TILE, WMMA_TILE, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_TILE, WMMA_TILE, WMMA_TILE, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_TILE, WMMA_TILE, WMMA_TILE, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += WMMA_TILE)
    {
        wmma::load_matrix_sync(a_frag, A + warp_m * K + k, K);
        wmma::load_matrix_sync(b_frag, B + k * N + warp_n, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    wmma::store_matrix_sync(C + warp_m * N + warp_n, c_frag, N, wmma::mem_row_major);
}

/* ============================================================
 *  Kernel 3: cp.async 双缓冲 + Shared Memory + Tensor Core WMMA
 * ============================================================ */
__global__ void gemm_wmma_double_buffer_kernel(const half* __restrict__ A,
                                               const half* __restrict__ B,
                                               float* __restrict__ C,
                                               int M, int N, int K)
{
    // 2 级共享内存缓冲：sa/sb 各存当前计算块(curr)和正在异步预取的下一块(next)
    // 显式 16 字节对齐以满足 int4 / wmma / cp.async 的地址对齐前提
    __shared__ __align__(16) half sa[2][WMMA_TILE][WMMA_TILE];
    __shared__ __align__(16) half sb[2][WMMA_TILE][WMMA_TILE];

    int m0 = blockIdx.y * WMMA_TILE;
    int n0 = blockIdx.x * WMMA_TILE;
    if (m0 >= M || n0 >= N)
    {
        return;
    }

    // 单个 Warp(32 线程) 负责加载 16x16=256 个 half(512 字节)：每线程每次搬 16 字节(8 个 half)
    int lane = threadIdx.x;
    int load_row = lane / 2;
    int load_col = (lane % 2) * 8;

    wmma::fragment<wmma::matrix_a, WMMA_TILE, WMMA_TILE, WMMA_TILE, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_TILE, WMMA_TILE, WMMA_TILE, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_TILE, WMMA_TILE, WMMA_TILE, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int num_k_tiles = K / WMMA_TILE;
    int curr_stage = 0;

    // 流水线 Prologue：预取第 0 块到 stage 0 并等待就绪
    copy_16b_gmem_to_smem(&sa[0][load_row][load_col], A + (m0 + load_row) * K + load_col);
    copy_16b_gmem_to_smem(&sb[0][load_row][load_col], B + load_row * N + n0 + load_col);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // 流水线主循环：异步预取第 k_tile 块的同时，计算第 k_tile-1 块，将访存藏在计算后
    for (int k_tile = 1; k_tile < num_k_tiles; ++k_tile)
    {
        int next_stage = curr_stage ^ 1;
        int k_offset = k_tile * WMMA_TILE;

        copy_16b_gmem_to_smem(&sa[next_stage][load_row][load_col],
                              A + (m0 + load_row) * K + k_offset + load_col);
        copy_16b_gmem_to_smem(&sb[next_stage][load_row][load_col],
                              B + (k_offset + load_row) * N + n0 + load_col);
        cp_async_commit();

        // 当前缓冲块已就绪，直接送入 Tensor Core 乘加
        wmma::load_matrix_sync(a_frag, &sa[curr_stage][0][0], WMMA_TILE);
        wmma::load_matrix_sync(b_frag, &sb[curr_stage][0][0], WMMA_TILE);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        // 等待下一缓冲块拷贝完毕并同步，防止下一轮读写踩踏同一块共享内存
        cp_async_wait<0>();
        __syncthreads();
        curr_stage = next_stage;
    }

    // 流水线 Epilogue：消化最后一块已经载入 curr_stage 的数据
    wmma::load_matrix_sync(a_frag, &sa[curr_stage][0][0], WMMA_TILE);
    wmma::load_matrix_sync(b_frag, &sb[curr_stage][0][0], WMMA_TILE);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

    wmma::store_matrix_sync(C + m0 * N + n0, c_frag, N, wmma::mem_row_major);
}

/* ============================================================
 *  主机辅助：CPU 参考实现与统一计时评测
 * ============================================================ */

void gemm_cpu_ref(const half* A, const half* B, float* C, int M, int N, int K)
{
    for (int i = 0; i < M; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                sum += __half2float(A[i * K + k]) * __half2float(B[k * N + j]);
            }
            C[i * N + j] = sum;
        }
    }
}

/** @brief 统一封装计时、TFLOPS 换算与结果误差检查，消除多 Kernel 评测重复代码 */
template <typename LaunchFn>
int run_and_verify_gemm(const char* label, LaunchFn launch,
                        float* d_C, float* h_C, const float* h_ref,
                        int M, int N, int K)
{
    size_t c_bytes = static_cast<size_t>(M) * N * sizeof(float);
    CUDA_SAFE_CALL(cudaMemset(d_C, 0, c_bytes));

    // 先预热一次以触发驱动上下文与指令缓存
    launch();
    CHECK_KERNEL_ERROR();

    GpuTimer timer;
    gpu_timer_init(&timer);
    gpu_timer_start(&timer);
    for (int i = 0; i < BENCH_ITERS; ++i)
    {
        launch();
    }
    gpu_timer_stop(&timer);
    CHECK_KERNEL_ERROR();

    double avg_ms = gpu_timer_get_elapsed_ms(&timer) / BENCH_ITERS;
    double flops = 2.0 * M * N * K;
    double tflops = (flops / (avg_ms / 1000.0)) / 1e12;
    gpu_timer_destroy(&timer);

    CUDA_SAFE_CALL(cudaMemcpy(h_C, d_C, c_bytes, cudaMemcpyDeviceToHost));
    int ok = compare_float_arrays(h_C, h_ref, M * N, WMMA_TOLERANCE);
    printf("  %-30s | %8.4f ms | %7.3f TFLOPS | %s\n",
           label, avg_ms, tflops, ok ? "通过" : "失败");
    return ok;
}

int main(void)
{
    printf("\n=============================================================\n");
    printf("  Day 91: Tensor Core (WMMA) 与 cp.async 双缓冲 GEMM 实战      \n");
    printf("=============================================================\n\n");

    print_device_info();

    cudaDeviceProp prop;
    CUDA_SAFE_CALL(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5))
    {
        printf("[提示] 本示例需 Turing (sm_75) 及以上显卡支持 WMMA，当前计算能力 %d.%d。\n",
               prop.major, prop.minor);
    }

    int M = MAT_M, N = MAT_N, K = MAT_K;
    size_t a_bytes = static_cast<size_t>(M) * K * sizeof(half);
    size_t b_bytes = static_cast<size_t>(K) * N * sizeof(half);
    size_t c_bytes = static_cast<size_t>(M) * N * sizeof(float);

    half* h_A = (half*)malloc(a_bytes);
    half* h_B = (half*)malloc(b_bytes);
    float* h_C = (float*)malloc(c_bytes);
    float* h_ref = (float*)malloc(c_bytes);
    if (!h_A || !h_B || !h_C || !h_ref)
    {
        fprintf(stderr, "[错误] 主机内存分配失败！\n");
        free(h_A); free(h_B); free(h_C); free(h_ref);
        return EXIT_FAILURE;
    }

    // 用小范围随机半精度数值初始化，减少 CPU/GPU 累加误差漂移
    srand(42);
    for (int i = 0; i < M * K; ++i)
    {
        h_A[i] = __float2half(((float)rand() / RAND_MAX - 0.5f) * 0.5f);
    }
    for (int i = 0; i < K * N; ++i)
    {
        h_B[i] = __float2half(((float)rand() / RAND_MAX - 0.5f) * 0.5f);
    }

    printf("[主机] 正在计算 %dx%dx%d CPU 参考结果 ...\n", M, N, K);
    gemm_cpu_ref(h_A, h_B, h_ref, M, N, K);

    half *d_A = NULL, *d_B = NULL;
    float *d_C = NULL;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_A, a_bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_B, b_bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_C, c_bytes));
    CUDA_SAFE_CALL(cudaMemcpy(d_A, h_A, a_bytes, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_B, h_B, b_bytes, cudaMemcpyHostToDevice));

    printf("\n  %-30s | %-11s | %-14s | %s\n", "Kernel 实现", "平均耗时", "吞吐", "校验");
    printf("  -------------------------------+-------------+----------------+------\n");

    dim3 scalar_block(SCALAR_TILE, SCALAR_TILE);
    dim3 scalar_grid((N + SCALAR_TILE - 1) / SCALAR_TILE, (M + SCALAR_TILE - 1) / SCALAR_TILE);
    int ok1 = run_and_verify_gemm(
        "1. CUDA Core 标量 Tiled",
        [&]() { gemm_scalar_tiled_kernel<<<scalar_grid, scalar_block>>>(d_A, d_B, d_C, M, N, K); },
        d_C, h_C, h_ref, M, N, K);

    dim3 wmma_block(32, 4);
    dim3 wmma_grid((N + 63) / 64, (M + 15) / 16);
    int ok2 = run_and_verify_gemm(
        "2. Tensor Core WMMA 基础",
        [&]() { gemm_wmma_basic_kernel<<<wmma_grid, wmma_block>>>(d_A, d_B, d_C, M, N, K); },
        d_C, h_C, h_ref, M, N, K);

    dim3 db_block(32, 1);
    dim3 db_grid((N + 15) / 16, (M + 15) / 16);
    int ok3 = run_and_verify_gemm(
        u8"3. WMMA + cp.async 双缓冲",
        [&]() { gemm_wmma_double_buffer_kernel<<<db_grid, db_block>>>(d_A, d_B, d_C, M, N, K); },
        d_C, h_C, h_ref, M, N, K);

    CUDA_SAFE_CALL(cudaFree(d_A));
    CUDA_SAFE_CALL(cudaFree(d_B));
    CUDA_SAFE_CALL(cudaFree(d_C));
    free(h_A); free(h_B); free(h_C); free(h_ref);

    int all_ok = ok1 && ok2 && ok3;
    printf(u8"\n[结论] %s\n\n", all_ok ? u8"全部 Tensor Core 版本校验通过！" : u8"存在校验失败项！");
    return all_ok ? 0 : 1;
}
