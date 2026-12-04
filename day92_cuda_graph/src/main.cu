/******************************************************************************
 * @file    main.cu
 * @brief   Day 92: CUDA Graph 捕获与发射 — 消除高频小 Kernel 启动开销
 * @details 在 LLM 自回归 Decode 等场景中，每步包含大量耗时极短（微秒级）的小 Kernel，
 *          逐个发射会导致 CPU 调度延迟成为瓶颈。
 *          本程序对比：
 *            1. 传统循环逐个发射 80 个小 Kernel
 *            2. cudaStreamBeginCapture 捕获整条执行链 -> 一次 cudaGraphLaunch 发射
 *            3. 展示固定显存地址原地更新数据 + 重复重放图的工程模式
 ******************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "cuda_utils.h"
#include "math_utils.h"
#include "timer.h"

// 使用较小向量以凸显 Launch Overhead（小算子场景下 CPU 发射耗时远大于算力耗时）
#define VEC_SIZE 4096
#define BLOCK_SIZE 256
#define GRAPH_STEPS 80
#define OUTER_ITERS 30
#define TOLERANCE 1e-5f

/**
 * @brief  模拟 Decode 链路中的一个轻量算子步骤
 * @details 使用 ping-pong 缓冲区 d_in -> d_out，每步做轻量缩放与偏置更新
 */
__global__ void tiny_step_kernel(const float* __restrict__ d_in,
                                 float* __restrict__ d_out,
                                 float scale, float bias, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n)
    {
        d_out[tid] = d_in[tid] * scale + bias;
    }
}

/** @brief 将一段多步 Kernel 链封装为统一发射函数，便于传统循环与图捕获复用完全一致的拓扑 */
void launch_step_chain(cudaStream_t stream, float* d_buf_a, float* d_buf_b,
                       int n, int steps)
{
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (int s = 0; s < steps; ++s)
    {
        // ping-pong 交替读写，避免单步读写同一块缓冲区产生竞态
        const float* in_ptr = (s % 2 == 0) ? d_buf_a : d_buf_b;
        float* out_ptr = (s % 2 == 0) ? d_buf_b : d_buf_a;
        tiny_step_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(in_ptr, out_ptr, 0.999f, 0.001f, n);
    }
}

int main(void)
{
    printf("\n=============================================================\n");
    printf("  Day 92: CUDA Graph 捕获与重放 — 消除小 Kernel 启动开销     \n");
    printf("=============================================================\n\n");

    print_device_info();

    size_t bytes = VEC_SIZE * sizeof(float);
    float* h_init = (float*)malloc(bytes);
    float* h_normal = (float*)malloc(bytes);
    float* h_graph = (float*)malloc(bytes);
    if (!h_init || !h_normal || !h_graph)
    {
        fprintf(stderr, "[错误] 主机内存分配失败！\n");
        free(h_init); free(h_normal); free(h_graph);
        return EXIT_FAILURE;
    }

    srand(123);
    init_random_float(h_init, VEC_SIZE, -1.0f, 1.0f);

    float *d_buf_a = NULL, *d_buf_b = NULL;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_buf_a, bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_buf_b, bytes));

    cudaStream_t stream;
    CUDA_SAFE_CALL(cudaStreamCreate(&stream));

    /* --------------------------------------------------------
     *  1. 基线：传统循环逐个发射 Kernel
     * -------------------------------------------------------- */
    CUDA_SAFE_CALL(cudaMemcpyAsync(d_buf_a, h_init, bytes, cudaMemcpyHostToDevice, stream));
    launch_step_chain(stream, d_buf_a, d_buf_b, VEC_SIZE, GRAPH_STEPS);
    CUDA_SAFE_CALL(cudaStreamSynchronize(stream));

    GpuTimer timer_normal;
    gpu_timer_init(&timer_normal);
    gpu_timer_start(&timer_normal);
    for (int it = 0; it < OUTER_ITERS; ++it)
    {
        // 每轮均从同一份初始数据出发，保证基线与图回放输入完全等价
        CUDA_SAFE_CALL(cudaMemcpyAsync(d_buf_a, h_init, bytes, cudaMemcpyHostToDevice, stream));
        launch_step_chain(stream, d_buf_a, d_buf_b, VEC_SIZE, GRAPH_STEPS);
    }
    CUDA_SAFE_CALL(cudaStreamSynchronize(stream));
    gpu_timer_stop(&timer_normal);

    // GRAPH_STEPS 为偶数时最终结果落在 d_buf_a，奇数时落在 d_buf_b
    float* final_dev_ptr = (GRAPH_STEPS % 2 == 0) ? d_buf_a : d_buf_b;
    CUDA_SAFE_CALL(cudaMemcpy(h_normal, final_dev_ptr, bytes, cudaMemcpyDeviceToHost));
    double normal_ms = gpu_timer_get_elapsed_ms(&timer_normal) / OUTER_ITERS;

    /* --------------------------------------------------------
     *  2. CUDA Graph：Stream Capture 捕获拓扑 + 实例化
     *  约束提醒：捕获期间禁止同步调用(cudaDeviceSynchronize)及动态 cudaMalloc/Free
     * -------------------------------------------------------- */
    cudaGraph_t graph = NULL;
    cudaGraphExec_t graph_exec = NULL;

    // 捕获期间显存指针必须保持静态固定，后续更新输入只需往固定 d_buf_a 原地拷贝新数据
    CUDA_SAFE_CALL(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_step_chain(stream, d_buf_a, d_buf_b, VEC_SIZE, GRAPH_STEPS);
    CUDA_SAFE_CALL(cudaStreamEndCapture(stream, &graph));
    CUDA_SAFE_CALL(cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0));

    // 先做一次预热重放（首次 Launch 可能触发图内部初始化）
    CUDA_SAFE_CALL(cudaMemcpyAsync(d_buf_a, h_init, bytes, cudaMemcpyHostToDevice, stream));
    CUDA_SAFE_CALL(cudaGraphLaunch(graph_exec, stream));
    CUDA_SAFE_CALL(cudaStreamSynchronize(stream));

    GpuTimer timer_graph;
    gpu_timer_init(&timer_graph);
    gpu_timer_start(&timer_graph);
    for (int it = 0; it < OUTER_ITERS; ++it)
    {
        // 原地更新静态缓冲区后，仅用 1 次 cudaGraphLaunch 发射全部 80 步 Kernel
        CUDA_SAFE_CALL(cudaMemcpyAsync(d_buf_a, h_init, bytes, cudaMemcpyHostToDevice, stream));
        CUDA_SAFE_CALL(cudaGraphLaunch(graph_exec, stream));
    }
    CUDA_SAFE_CALL(cudaStreamSynchronize(stream));
    gpu_timer_stop(&timer_graph);

    CUDA_SAFE_CALL(cudaMemcpy(h_graph, final_dev_ptr, bytes, cudaMemcpyDeviceToHost));
    double graph_ms = gpu_timer_get_elapsed_ms(&timer_graph) / OUTER_ITERS;

    int is_ok = compare_float_arrays(h_normal, h_graph, VEC_SIZE, TOLERANCE);

    printf("  [配置] 向量长度=%d, 链长=%d 个 Kernel, 外层平均=%d 轮\n\n",
           VEC_SIZE, GRAPH_STEPS, OUTER_ITERS);
    printf("  传统逐个发射平均耗时 : %.4f ms\n", normal_ms);
    printf("  CUDA Graph 发射耗时  : %.4f ms (加速比 %.2fx)\n",
           graph_ms, (graph_ms > 0.0) ? (normal_ms / graph_ms) : 0.0);
    printf("  结果一致性校验       : %s\n\n", is_ok ? "通过" : "失败");

    printf("  工程落地关键要点：\n");
    printf("    1. 静态地址契约：输入/输出显存地址需预先固定（如预分配 KV Pool）\n");
    printf("    2. 变长动态 Shape：通常按 Batch Size/序列长度做离散分桶（Bucketing）各建一张图\n");
    printf("    3. 捕获禁区：禁止在 Capture 区间做 cudaDeviceSynchronize、cudaMalloc 或 CPU 分支打印\n\n");

    CUDA_SAFE_CALL(cudaGraphExecDestroy(graph_exec));
    CUDA_SAFE_CALL(cudaGraphDestroy(graph));
    CUDA_SAFE_CALL(cudaStreamDestroy(stream));
    gpu_timer_destroy(&timer_normal);
    gpu_timer_destroy(&timer_graph);
    CUDA_SAFE_CALL(cudaFree(d_buf_a));
    CUDA_SAFE_CALL(cudaFree(d_buf_b));
    free(h_init); free(h_normal); free(h_graph);

    return is_ok ? 0 : 1;
}
