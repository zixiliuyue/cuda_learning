/******************************************************************************
 * @file    main.cu
 * @brief   Day 94: PagedAttention 原生 CUDA Decode Kernel 实现
 * @details 将 Day 31 (FlashAttention Online Softmax) 与 Day 50 (KV Block 分页管理)
 *          合并落成真实可编译的 GPU Kernel：
 *            - 物理 KV Pool 形状: [num_phys_blocks, num_heads, kv_block_size, head_dim]
 *            - block_tables 形状: [batch_size, max_blocks_per_seq]
 *            - 每个 Warp (32 线程) 协同处理一个 (seq_id, head_id)，按页表从非连续物理块
 *              读取历史 K/V，并用 Online Softmax 单遍流式算出输出向量。
 ******************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "cuda_utils.h"
#include "math_utils.h"
#include "timer.h"

#define BATCH_SIZE 4
#define NUM_HEADS 4
#define HEAD_DIM 64           // 32 线程的 Warp 每线程负责 2 个特征维 (lane 与 lane+32)
#define KV_BLOCK_SIZE 8       // 每个物理 KV 页容纳 8 个 token
#define MAX_BLOCKS_PER_SEQ 8  // 单请求最多 64 个历史 token
#define NUM_PHYS_BLOCKS 32
#define TOLERANCE 1e-4f

/**
 * @brief  PagedAttention 单步 Decode CUDA Kernel
 * @param  d_q            当前查询向量 [batch_size, num_heads, head_dim]
 * @param  d_k_cache      物理 K 块池 [num_phys_blocks, num_heads, kv_block_size, head_dim]
 * @param  d_v_cache      物理 V 块池 [num_phys_blocks, num_heads, kv_block_size, head_dim]
 * @param  d_block_tables 页表 [batch_size, max_blocks_per_seq]，存物理块编号
 * @param  d_context_lens 各请求实际序列长度 [batch_size]
 * @param  d_out          注意力输出 [batch_size, num_heads, head_dim]
 * @param  scale          缩放因子 1 / sqrt(head_dim)
 */
__global__ void paged_attention_decode_kernel(const float* __restrict__ d_q,
                                              const float* __restrict__ d_k_cache,
                                              const float* __restrict__ d_v_cache,
                                              const int* __restrict__ d_block_tables,
                                              const int* __restrict__ d_context_lens,
                                              float* __restrict__ d_out,
                                              int num_heads,
                                              int kv_block_size,
                                              int max_blocks_per_seq,
                                              float scale)
{
    int head_id = blockIdx.x;
    int seq_id = blockIdx.y;
    int lane = threadIdx.x;  // 0..31，Warp 内每个线程同时承担 dim=lane 与 dim=lane+32

    int ctx_len = d_context_lens[seq_id];
    int q_offset = (seq_id * num_heads + head_id) * HEAD_DIM;

    // 查询向量常驻寄存器，避免循环内重复从全局内存加载
    float q0 = d_q[q_offset + lane];
    float q1 = d_q[q_offset + lane + 32];

    // 未归一化 Online Softmax 状态：首步单独初始化，防止 -INF - (-INF) 产生 NaN
    float m_prev = 0.0f;
    float l_prev = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const int* seq_table = d_block_tables + seq_id * max_blocks_per_seq;

    for (int t = 0; t < ctx_len; ++t)
    {
        int logical_blk = t / kv_block_size;
        int blk_offset = t % kv_block_size;
        int phys_blk = seq_table[logical_blk];

        // 根据物理块号反查离散 KV Cache 偏移；同一 Warp 内部连续访问 64 维特征，保持合并访存
        int kv_base = ((phys_blk * num_heads + head_id) * kv_block_size + blk_offset) * HEAD_DIM;
        float k0 = d_k_cache[kv_base + lane];
        float k1 = d_k_cache[kv_base + lane + 32];

        float partial_qk = q0 * k0 + q1 * k1;
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            partial_qk += __shfl_down_sync(0xFFFFFFFF, partial_qk, offset);
        }
        // 将 lane 0 得到的完整点积广播到同 Warp 全部 32 个线程
        float qk = __shfl_sync(0xFFFFFFFF, partial_qk, 0) * scale;

        float v0 = d_v_cache[kv_base + lane];
        float v1 = d_v_cache[kv_base + lane + 32];

        if (t == 0)
        {
            m_prev = qk;
            l_prev = 1.0f;
            acc0 = v0;
            acc1 = v1;
        }
        else
        {
            float m_new = fmaxf(m_prev, qk);
            float exp_old = expf(m_prev - m_new);
            float exp_curr = expf(qk - m_new);
            l_prev = l_prev * exp_old + exp_curr;
            acc0 = acc0 * exp_old + exp_curr * v0;
            acc1 = acc1 * exp_old + exp_curr * v1;
            m_prev = m_new;
        }
    }

    if (l_prev > 0.0f)
    {
        d_out[q_offset + lane] = acc0 / l_prev;
        d_out[q_offset + lane + 32] = acc1 / l_prev;
    }
    else
    {
        d_out[q_offset + lane] = 0.0f;
        d_out[q_offset + lane + 32] = 0.0f;
    }
}

/** @brief CPU 标准两遍 Softmax 参考实现，用于交叉验证 GPU Online Softmax + 页表映射结果 */
void paged_attention_cpu_ref(const float* h_q, const float* h_k_cache, const float* h_v_cache,
                             const int* h_block_tables, const int* h_context_lens,
                             float* h_out, int batch_size, int num_heads,
                             int kv_block_size, int max_blocks_per_seq, float scale)
{
    float scores[MAX_BLOCKS_PER_SEQ * KV_BLOCK_SIZE];
    for (int s = 0; s < batch_size; ++s)
    {
        int ctx_len = h_context_lens[s];
        const int* table = h_block_tables + s * max_blocks_per_seq;
        for (int h = 0; h < num_heads; ++h)
        {
            int q_off = (s * num_heads + h) * HEAD_DIM;
            if (ctx_len <= 0)
            {
                for (int d = 0; d < HEAD_DIM; ++d) h_out[q_off + d] = 0.0f;
                continue;
            }

            float max_s = -1e30f;
            for (int t = 0; t < ctx_len; ++t)
            {
                int phys_blk = table[t / kv_block_size];
                int blk_off = t % kv_block_size;
                int kv_base = ((phys_blk * num_heads + h) * kv_block_size + blk_off) * HEAD_DIM;
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d)
                {
                    dot += h_q[q_off + d] * h_k_cache[kv_base + d];
                }
                scores[t] = dot * scale;
                if (scores[t] > max_s) max_s = scores[t];
            }

            float sum_exp = 0.0f;
            for (int t = 0; t < ctx_len; ++t)
            {
                scores[t] = expf(scores[t] - max_s);
                sum_exp += scores[t];
            }

            for (int d = 0; d < HEAD_DIM; ++d)
            {
                float acc = 0.0f;
                for (int t = 0; t < ctx_len; ++t)
                {
                    int phys_blk = table[t / kv_block_size];
                    int blk_off = t % kv_block_size;
                    int kv_base = ((phys_blk * num_heads + h) * kv_block_size + blk_off) * HEAD_DIM;
                    acc += (scores[t] / sum_exp) * h_v_cache[kv_base + d];
                }
                h_out[q_off + d] = acc;
            }
        }
    }
}

int main(void)
{
    printf("\n=============================================================\n");
    printf("  Day 94: PagedAttention 原生 CUDA Decode Kernel 实战        \n");
    printf("=============================================================\n\n");

    print_device_info();

    int q_elems = BATCH_SIZE * NUM_HEADS * HEAD_DIM;
    int kv_elems = NUM_PHYS_BLOCKS * NUM_HEADS * KV_BLOCK_SIZE * HEAD_DIM;
    int table_elems = BATCH_SIZE * MAX_BLOCKS_PER_SEQ;

    size_t q_bytes = q_elems * sizeof(float);
    size_t kv_bytes = kv_elems * sizeof(float);
    size_t table_bytes = table_elems * sizeof(int);
    size_t len_bytes = BATCH_SIZE * sizeof(int);

    float* h_q = (float*)malloc(q_bytes);
    float* h_k_cache = (float*)malloc(kv_bytes);
    float* h_v_cache = (float*)malloc(kv_bytes);
    float* h_out = (float*)malloc(q_bytes);
    float* h_ref = (float*)malloc(q_bytes);
    int* h_block_tables = (int*)malloc(table_bytes);
    int h_context_lens[BATCH_SIZE] = {19, 35, 7, 42};  // 变长序列，跨越多个 KV 页

    if (!h_q || !h_k_cache || !h_v_cache || !h_out || !h_ref || !h_block_tables)
    {
        fprintf(stderr, "[错误] 主机内存分配失败！\n");
        free(h_q); free(h_k_cache); free(h_v_cache); free(h_out); free(h_ref); free(h_block_tables);
        return EXIT_FAILURE;
    }

    srand(2026);
    init_random_float(h_q, q_elems, -0.5f, 0.5f);
    init_random_float(h_k_cache, kv_elems, -0.5f, 0.5f);
    init_random_float(h_v_cache, kv_elems, -0.5f, 0.5f);

    // 故意构造乱序交错的物理块映射，模拟多请求并发释放/复用后离散分布的真实 KV 池
    for (int i = 0; i < table_elems; ++i) h_block_tables[i] = -1;
    int next_phys = 0;
    for (int step = 0; step < MAX_BLOCKS_PER_SEQ; ++step)
    {
        for (int s = 0; s < BATCH_SIZE; ++s)
        {
            int needed_blocks = (h_context_lens[s] + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
            if (step < needed_blocks)
            {
                h_block_tables[s * MAX_BLOCKS_PER_SEQ + step] = next_phys++;
            }
        }
    }

    printf("[主机] 变长请求配置 (block_size=%d): ", KV_BLOCK_SIZE);
    for (int s = 0; s < BATCH_SIZE; ++s) printf("seq%d=%d ", s, h_context_lens[s]);
    printf("(共占用 %d / %d 个物理块)\n", next_phys, NUM_PHYS_BLOCKS);

    float scale = 1.0f / sqrtf((float)HEAD_DIM);
    paged_attention_cpu_ref(h_q, h_k_cache, h_v_cache, h_block_tables, h_context_lens,
                            h_ref, BATCH_SIZE, NUM_HEADS, KV_BLOCK_SIZE, MAX_BLOCKS_PER_SEQ, scale);

    float *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_out = NULL;
    int *d_tables = NULL, *d_lens = NULL;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_q, q_bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_k, kv_bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_v, kv_bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_out, q_bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_tables, table_bytes));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_lens, len_bytes));

    CUDA_SAFE_CALL(cudaMemcpy(d_q, h_q, q_bytes, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_k, h_k_cache, kv_bytes, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_v, h_v_cache, kv_bytes, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_tables, h_block_tables, table_bytes, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_lens, h_context_lens, len_bytes, cudaMemcpyHostToDevice));

    dim3 grid(NUM_HEADS, BATCH_SIZE);
    dim3 block(32, 1);  // 每 Block 1 个 Warp 处理 64 维特征

    GpuTimer timer;
    gpu_timer_init(&timer);
    gpu_timer_start(&timer);
    paged_attention_decode_kernel<<<grid, block>>>(
        d_q, d_k, d_v, d_tables, d_lens, d_out,
        NUM_HEADS, KV_BLOCK_SIZE, MAX_BLOCKS_PER_SEQ, scale);
    gpu_timer_stop(&timer);
    CHECK_KERNEL_ERROR();

    CUDA_SAFE_CALL(cudaMemcpy(h_out, d_out, q_bytes, cudaMemcpyDeviceToHost));
    int ok = compare_float_arrays(h_out, h_ref, q_elems, TOLERANCE);

    printf("  PagedAttention Decode Kernel 耗时 : %.4f ms\n", gpu_timer_get_elapsed_ms(&timer));
    printf("  与 CPU 两遍 Softmax 参考比对      : %s\n\n", ok ? "通过" : "失败");

    gpu_timer_destroy(&timer);
    CUDA_SAFE_CALL(cudaFree(d_q));
    CUDA_SAFE_CALL(cudaFree(d_k));
    CUDA_SAFE_CALL(cudaFree(d_v));
    CUDA_SAFE_CALL(cudaFree(d_out));
    CUDA_SAFE_CALL(cudaFree(d_tables));
    CUDA_SAFE_CALL(cudaFree(d_lens));
    free(h_q); free(h_k_cache); free(h_v_cache); free(h_out); free(h_ref); free(h_block_tables);

    return ok ? 0 : 1;
}
