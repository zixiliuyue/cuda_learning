/******************************************************************************
 * @file    main.cu
 * @brief   Day 93: AI 生成 CUDA 代码审阅与排错靶场（Code Review Lab）
 * @details 汇总 AI 写 CUDA Kernel 时最常见、但往往“能编过却隐藏致命 Bug”的 4 类陷阱：
 *            案例 1: 条件分支内调用 __syncthreads() 导致 Warp 死锁
 *            案例 2: 缺少同步保护的跨线程写入竞态（Data Race）
 *            案例 3: 尾部越界 (tid <= n) 与漏掉异步错误检查
 *            案例 4: 未校验 16 字节对齐 / 非 4 倍数尾部的 float4 强转崩溃
 *
 *          默认编译运行“修复后的正确版本”以通过全量自检；
 *          如需在真机上用 compute-sanitizer 复现故障，编译时加上：
 *            -DENABLE_BUGGY_DEMO=1   (会保留反例 Kernel 供对比排查)
 ******************************************************************************/

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "cuda_utils.h"
#include "math_utils.h"

#define BLOCK_SIZE 256
#define TEST_N 1009  // 故意选用非 256、非 4 整数倍的素数长度，专门暴露边界与对齐 bug
#define TOLERANCE 1e-4f

/* ============================================================
 *  案例 1: 条件分支内 __syncthreads() 死锁 vs 安全栅栏
 * ============================================================ */

#ifdef ENABLE_BUGGY_DEMO
// [AI 常见错误写法]：最后一个 Block 中 tid >= n 的线程直接跳过或走另一分支，
// 永远无法抵达同一条 __syncthreads()，引发死锁或未定义行为
__global__ void bad_branch_barrier_kernel(const float* in, float* out, int n)
{
    __shared__ float smem[BLOCK_SIZE];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n)
    {
        smem[threadIdx.x] = in[tid];
        __syncthreads();  // 危险！非全体线程都能到达此栅栏
        int neighbor = (threadIdx.x + 1 < blockDim.x && tid + 1 < n) ? threadIdx.x + 1 : threadIdx.x;
        out[tid] = smem[threadIdx.x] + smem[neighbor];
    }
}
#endif

/** @brief [正确写法]：让整个 Block 的所有线程都统一到达 __syncthreads()，再用哨兵值保护越界 */
__global__ void fixed_branch_barrier_kernel(const float* __restrict__ in,
                                            float* __restrict__ out, int n)
{
    __shared__ float smem[BLOCK_SIZE];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // 所有线程无条件写入共享内存（越界线程填 0.0f），确保 100% 进入后续栅栏
    smem[threadIdx.x] = (tid < n) ? in[tid] : 0.0f;
    __syncthreads();

    if (tid < n)
    {
        int neighbor = (threadIdx.x + 1 < blockDim.x && tid + 1 < n) ? threadIdx.x + 1 : threadIdx.x;
        out[tid] = smem[threadIdx.x] + smem[neighbor];
    }
}

/* ============================================================
 *  案例 2: 非对称竞态 (Data Race) vs 安全归约
 * ============================================================ */

#ifdef ENABLE_BUGGY_DEMO
// [AI 常见错误写法]：多个线程同时对 *sum_out 做读-改-写，发生严重写覆盖丢失
__global__ void bad_race_sum_kernel(const float* in, float* sum_out, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n)
    {
        *sum_out += in[tid];  // 危险！非原子累加产生 Data Race
    }
}
#endif

/** @brief [正确写法]：先在 Block 内做共享内存树形归约，再用 atomicAdd 汇总一次 */
__global__ void fixed_safe_sum_kernel(const float* __restrict__ in,
                                      float* __restrict__ sum_out, int n)
{
    __shared__ float smem[BLOCK_SIZE];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    smem[threadIdx.x] = (tid < n) ? in[tid] : 0.0f;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        atomicAdd(sum_out, smem[0]);
    }
}

/* ============================================================
 *  案例 3 & 4: 对齐检查 + 尾部防越界 float4 向量化缩放
 * ============================================================ */

#ifdef ENABLE_BUGGY_DEMO
// [AI 常见错误写法]：直接强转 float4* 且忽略非 4 倍数尾部，或条件写成 tid <= n / 4 越界
__global__ void bad_float4_scale_kernel(const float* in, float* out, float scale, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid <= n / 4)  // 危险！当 tid == n / 4 时在尾部越界写穿缓冲区
    {
        float4 v = reinterpret_cast<const float4*>(in)[tid];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        reinterpret_cast<float4*>(out)[tid] = v;
    }
}
#endif

/**
 * @brief [正确写法]：仅当满足 16 字节对齐时主段走 float4 向量化，尾部单独标量收尾；
 *        若指针未对齐（如切片指针），自动降级为标量合并访存，防止硬件对齐崩溃
 */
__global__ void fixed_safe_scale_kernel(const float* __restrict__ in,
                                        float* __restrict__ out,
                                        float scale, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    bool aligned_16 = (((uintptr_t)in & 15) == 0) && (((uintptr_t)out & 15) == 0);

    if (aligned_16)
    {
        int vec_count = n / 4;
        if (tid < vec_count)
        {
            float4 v = reinterpret_cast<const float4*>(in)[tid];
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
            v.w *= scale;
            reinterpret_cast<float4*>(out)[tid] = v;
        }
        // 处理无法凑满 float4 的末尾 1~3 个元素，绝不越界
        int tail_idx = vec_count * 4 + tid;
        if (tail_idx < n)
        {
            out[tail_idx] = in[tail_idx] * scale;
        }
    }
    else if (tid < n)
    {
        out[tid] = in[tid] * scale;
    }
}

int main(void)
{
    printf("\n=============================================================\n");
    printf("  Day 93: AI 生成 CUDA 代码审阅与排错靶场                    \n");
    printf("=============================================================\n\n");

    print_device_info();

    int n = TEST_N;
    size_t bytes = n * sizeof(float);
    float* h_in = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    float* h_ref = (float*)malloc(bytes);
    if (!h_in || !h_out || !h_ref)
    {
        fprintf(stderr, "[错误] 主机内存分配失败！\n");
        free(h_in); free(h_out); free(h_ref);
        return EXIT_FAILURE;
    }

    for (int i = 0; i < n; ++i)
    {
        h_in[i] = 1.0f + (i % 7) * 0.25f;
    }

    float *d_in = NULL, *d_out = NULL, *d_sum = NULL;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_in, bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_out, bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_sum, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    /* --- 校验 1：安全栅栏加法 --- */
    fixed_branch_barrier_kernel<<<grid, BLOCK_SIZE>>>(d_in, d_out, n);
    CHECK_KERNEL_ERROR();
    CUDA_SAFE_CALL(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
    {
        int local = i % BLOCK_SIZE;
        int neighbor = (local + 1 < BLOCK_SIZE && i + 1 < n) ? (i + 1) : i;
        h_ref[i] = h_in[i] + h_in[neighbor];
    }
    int ok1 = compare_float_arrays(h_out, h_ref, n, TOLERANCE);
    printf("  [案例 1] 条件分支 __syncthreads 修复验证 : %s\n", ok1 ? "通过" : "失败");

    /* --- 校验 2：无竞态树形归约 --- */
    CUDA_SAFE_CALL(cudaMemset(d_sum, 0, sizeof(float)));
    fixed_safe_sum_kernel<<<grid, BLOCK_SIZE>>>(d_in, d_sum, n);
    CHECK_KERNEL_ERROR();
    float h_sum = 0.0f, ref_sum = 0.0f;
    CUDA_SAFE_CALL(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) ref_sum += h_in[i];
    int ok2 = fabsf(h_sum - ref_sum) < 1e-2f;
    printf("  [案例 2] 归约 Data Race 修复验证        : %s (gpu=%.2f, cpu=%.2f)\n",
           ok2 ? "通过" : "失败", h_sum, ref_sum);

    /* --- 校验 3 & 4：非 4 倍数数组 + 未对齐切片指针的 float4 安全回退 --- */
    const float scale = 2.5f;
    fixed_safe_scale_kernel<<<grid, BLOCK_SIZE>>>(d_in, d_out, scale, n);
    CHECK_KERNEL_ERROR();
    CUDA_SAFE_CALL(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) h_ref[i] = h_in[i] * scale;
    int ok3 = compare_float_arrays(h_out, h_ref, n, TOLERANCE);

    // 故意错开 1 个 float（4 字节偏移，破坏 16 字节对齐），检验安全降级逻辑
    fixed_safe_scale_kernel<<<grid, BLOCK_SIZE>>>(d_in + 1, d_out + 1, scale, n - 1);
    CHECK_KERNEL_ERROR();
    CUDA_SAFE_CALL(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    int ok4 = compare_float_arrays(h_out + 1, h_ref + 1, n - 1, TOLERANCE);
    printf("  [案例 3] 非 4 倍数尾部防越界验证         : %s\n", ok3 ? "通过" : "失败");
    printf("  [案例 4] 非对齐指针安全回退验证          : %s\n", ok4 ? "通过" : "失败");

    CUDA_SAFE_CALL(cudaFree(d_in));
    CUDA_SAFE_CALL(cudaFree(d_out));
    CUDA_SAFE_CALL(cudaFree(d_sum));
    free(h_in); free(h_out); free(h_ref);

    int all_ok = ok1 && ok2 && ok3 && ok4;
    printf(u8"\n[结论] %s\n\n", all_ok ? u8"全部 Code Review 修复用例通过！" : u8"存在失败项！");
    return all_ok ? 0 : 1;
}
