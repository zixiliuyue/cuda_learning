/******************************************************************************
 * @file    main.cu
 * @brief   Day 4: 矩阵转置 - 错误处理与调试基础
 * @details 本程序实现矩阵转置: out[col][row] = in[row][col]
 *
 *          核心学习目标：
 *          1. 完整的 CUDA 错误处理流程（从分配内存到 Kernel 执行）
 *          2. 使用 CUDA_SAFE_CALL 宏包裹所有 CUDA API 调用
 *          3. 使用 CHECK_KERNEL_ERROR 检查异步 Kernel 错误
 *          4. 理解非合并内存访问（矩阵转置天然存在）
 *          5. 使用 printf 在 Kernel 中进行简单调试
 *          6. 编写防御性代码，优雅处理各种错误情况
 *
 *          转置操作的内存访问模式：
 *          - 读取输入矩阵：按行读取（连续访问，合并访问）
 *          - 写入输出矩阵：按列写入（跨行跳跃，非合并访问）
 *          这是理解内存优化重要性的经典案例。
 *
 * @author  CUDA 30天学习项目
 * @date    2026-07-18
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "cuda_utils.h"
#include "timer.h"
#include "math_utils.h"

/* ============================================================
 *  配置参数
 * ============================================================ */

#define MATRIX_ROWS 1024
#define MATRIX_COLS 1024
#define BLOCK_SIZE_X 16
#define BLOCK_SIZE_Y 16
// Shared Memory 分块转置采用 32x32 Tile（对应 GPU 32 个 Bank，便于直观暴露 32-way Bank Conflict）
#define TILE_DIM 32
#define TILE_BLOCK_ROWS 8
#define TOLERANCE 1e-5f

/* ============================================================
 *  Kernel 函数
 * ============================================================ */

/**
 * @brief  矩阵转置 Kernel（简单版本）
 * @param  d_in   输入矩阵（行优先展平）
 * @param  d_out  输出矩阵（行优先展平）
 * @param  width   输入矩阵列数（输出矩阵行数）
 * @param  height  输入矩阵行数（输出矩阵列数）
 * @return void
 *
 * @details 转置逻辑: out[col][row] = in[row][col]
 *          一维索引映射: out[col * height + row] = in[row * width + col]
 *
 *          内存访问模式分析：
 *          - 读取 d_in:  线程 (row, col) 读取 in[row*width + col]
 *                       同一 Warp 内的线程 col 递增，访问连续内存 -> 合并访问
 *          - 写入 d_out: 线程 (row, col) 写入 out[col*height + row]
 *                       同一 Warp 内的线程写入位置间隔 height -> 非合并访问
 */
__global__ void matrix_transpose_kernel(const float* d_in, float* d_out,
                                         int width, int height)
{
    // 计算当前线程负责的输入矩阵位置
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // 边界检查
    if (col < width && row < height)
    {
        // 读取输入矩阵元素（行优先，连续访问）
        float val = d_in[row * width + col];

        // 写入输出矩阵的转置位置（列优先映射到行优先）
        // out[col][row] 在行优先展平中的索引 = col * height + row
        d_out[col * height + row] = val;
    }
}

/**
 * @brief  矩阵转置 Kernel（带调试输出的版本）
 * @details 仅在 DEBUG 模式下启用 printf，展示如何在 Kernel 中调试
 */
__global__ void matrix_transpose_kernel_debug(const float* d_in, float* d_out,
                                               int width, int height)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height)
    {
        int in_idx = row * width + col;
        int out_idx = col * height + row;
        float val = d_in[in_idx];
        d_out[out_idx] = val;

        // 仅在特定条件下打印，避免输出过多
        // 条件：前几个线程且是第一个 Block
        if (blockIdx.x == 0 && blockIdx.y == 0 &&
            threadIdx.x < 2 && threadIdx.y < 2)
        {
            printf("  [Debug] Thread(%d,%d): in[%d]=%.4f -> out[%d]\n",
                   threadIdx.x, threadIdx.y, in_idx, val, out_idx);
        }
    }
}

/**
 * @brief  Shared Memory 分块转置 Kernel（通过模板参数 PAD 控制是否消除 Bank Conflict）
 * @tparam PAD  共享内存列填充大小：0 表示无 padding（阶段 2 按列读 tile 时产生 32-way Bank Conflict）；
 *              1 表示每行多分配 1 个 float（跨度 33），使相邻行同一列错开 1 个 Bank，消除冲突。
 *
 * @details 以 1024x1024 矩阵、Grid(32, 32)、Block(32, 8) 为例（TILE_DIM=32, TILE_BLOCK_ROWS=8）：
 *          - 每个 Block 负责搬运一个 32x32 的 Tile（行 0..31，列 0..31）。
 *          - Block 共有 32x8 = 256 个线程，即 8 个 Warp：
 *            * threadIdx.x = 0..31：横向 32 个线程，刚好铺满 Tile 的 32 列。
 *            * threadIdx.y = 0..7 ：纵向 8 个线程，对应 Warp 0 ~ Warp 7。
 *              同一 Warp 内 threadIdx.y 固定、threadIdx.x 从 0 递增到 31。
 *          - 因为纵向只有 8 个线程，每轮可同时处理 8 行，所以需要循环 32 / 8 = 4 轮（j = 0, 8, 16, 24），
 *            即每个线程共负责 4 行元素。
 */
template <int PAD>
__global__ void matrix_transpose_shared_kernel(const float* d_in, float* d_out,
                                               int width, int height)
{
    // 共享内存 Tile：PAD=0 时每行 32 个 float（与 32 个 Bank 整除）；
    // PAD=1 时每行 33 个 float，33 与 32 互质，阶段 2 按列访问会映射到全部 32 个不同 Bank
    __shared__ float tile[TILE_DIM][TILE_DIM + PAD];

    // (blockIdx.x, blockIdx.y) 为当前 Block 处理的 Tile 在 Grid 中的二维索引
    // x：当前线程负责的全局列坐标（threadIdx.x 在同一 Warp 内 0..31 连续递增）
    // y：当前线程在第 1 轮（j=0）负责的全局起始行坐标（同一 Warp 内 threadIdx.y 固定，y 也固定）
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // =========================================================================
    // 阶段 1：全局内存“按行合并读” -> 共享内存“按行连续写”（此阶段与 PAD 无关，均无 Bank Conflict）
    // =========================================================================
    // 1. 为什么是“按行读 d_in”而不是“按列读”？
    //    GPU 判断合并访问看的是【同一指令瞬间，同一 Warp 的 32 个线程同时访问的地址是否连续】，
    //    而不是看单个线程在 for 循环多轮之间跨行跳跃的地址。
    //    举例（以 blockIdx=(0,0)、width=1024、第 3 个 Warp 即 threadIdx.y=2 为例）：
    //      - 在 j=0 这一瞬间，该 Warp 的 32 个线程 y(=2) 和 j(=0) 完全相同，只有 x=threadIdx.x(0..31) 递增，
    //        同时读取 d_in[2*1024 + 0] ~ d_in[2*1024 + 31]，物理地址完全连续（同一行 128 字节）-> 合并读！
    //      - 写入 tile[2][0..31] 时，32 个线程依次写入 Bank 0 ~ Bank 31，也无 Bank Conflict。
    //
    // 2. 为什么 j 每次加 8（j = 0, 8, 16, 24）而不是加 1？为什么加 8 后要乘以 1024(width)？
    //    - 每轮循环 8 个 Warp（threadIdx.y = 0..7）已经在纵向同时读了 8 行，下一轮必须跳过这已读完的 8 行：
    //      * 第 1 轮 j=0 ：Warp 0..7 同时读取 Tile 的第 0 ~ 7 行
    //      * 第 2 轮 j=8 ：Warp 0..7 同时读取 Tile 的第 8 ~ 15 行
    //      * 第 3 轮 j=16：Warp 0..7 同时读取 Tile 的第 16 ~ 23 行
    //      * 第 4 轮 j=24：Warp 0..7 同时读取 Tile 的第 24 ~ 31 行
    //    - 换个视角（单个 Warp 的 4 轮任务，每个线程读 4 行）：
    //      * Warp 0（threadIdx.y=0）依次读第 0, 8, 16, 24 行
    //      * Warp 2（threadIdx.y=2）依次读第 2, 10, 18, 26 行
    //      * Warp 7（threadIdx.y=7）依次读第 7, 15, 23, 31 行
    //    - 乘以 width(1024) 是因为二维矩阵按行展平为一维数组，行号每跨 8 行，一维下标增加 8 * 1024。
    //    - （对比思考：若改用 y = blockIdx.y*32 + threadIdx.y*4 且 j=0,1,2,3 也能读完 32 行，
    //       但同一轮里 8 个 Warp 会分散读第 0,4,8,...,28 行；而 j+=8 让 8 个 Warp 在同轮紧邻着读第 0..7 行，
    //       Cache 局部性更好，且改 TILE_BLOCK_ROWS 时无需改坐标公式。）
    for (int j = 0; j < TILE_DIM; j += TILE_BLOCK_ROWS)
    {
        if (x < width && (y + j) < height)
        {
            // 例：j=0 时读取 d_in[y*width + x] 存入 tile[threadIdx.y][threadIdx.x]；
            //     j=8 时读取 d_in[(y+8)*width + x] 存入 tile[threadIdx.y + 8][threadIdx.x]。
            // j = 0 第0个线程 tile[0][0] = d_in[0][0]
            //       第1个线程 tile[0][1] = d_in[0][1]（对应一维 d_in[0 * width + 1]）
            // 这里还是原样写入共享内存 tile，后续阶段才会交换行列索引实现转置。
            // 注意：C/C++ 二维数组是 [行(y)][列(x)]，第 2 维 threadIdx.x 递增才是按行连续写
            tile[threadIdx.y + j][threadIdx.x] = d_in[(y + j) * width + x];
        }
    }

    // 必须等待整个 Block 完成加载，再跨行列读取共享内存；且此处不可放在条件分支内以免死锁
    __syncthreads();

    // 转置后的输出坐标：交换 Block 在 Grid 中的 (x, y) 索引，但线程级仍让 out_x 绑定 threadIdx.x，
    // 确保写回全局内存 d_out 时同一 Warp 依然保持连续地址（合并写）
    int out_x = blockIdx.y * TILE_DIM + threadIdx.x;
    int out_y = blockIdx.x * TILE_DIM + threadIdx.y;

    // =========================================================================
    // 阶段 2：共享内存“按列读取” -> 全局内存“按行合并写”（PAD=0 真正产生冲突的位置）
    // =========================================================================
    // 为了实现转置，读取共享内存时交换了行列下标：tile[threadIdx.x][threadIdx.y + j]。
    // 仍以第 3 个 Warp（threadIdx.y=2，threadIdx.x=0..31）在 j=0 时为例：
    //   线程 0 读 tile[0][2]、线程 1 读 tile[1][2]、...、线程 31 读 tile[31][2] -> 这才是按列读！
    //   - 当 PAD=0 时：tile 每行跨度为 32，相邻行同列相隔 32 个 float（32 % 32 == 0），
    //     这 32 个线程全部撞在同一个 Bank（Bank 2）上，触发 32-way Bank Conflict（被迫串行）。
    //   - 当 PAD=1 时：tile 每行跨度为 33，相邻行同列相隔 33 个 float（33 % 32 == 1），
    //     32 个线程依次落入 Bank 2, 3, ..., 31, 0, 1（全部 32 个不同 Bank），冲突彻底消除。
    for (int j = 0; j < TILE_DIM; j += TILE_BLOCK_ROWS)
    {
        if (out_x < height && (out_y + j) < width)
        {
            d_out[(out_y + j) * height + out_x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

/**
 * @brief  Shared Memory XOR Swizzle 分块转置 Kernel（无需 +1 padding 消除 Bank Conflict）
 * @details 保持 tile[32][32] 零额外空间开销，通过统一门牌规则 addr(r, c) = tile[r][c ^ r]
 *          在每行内部对列坐标做按位异或洗牌，使阶段 1 按行写入和阶段 2 按列读取均双射命中 32 个不同 Bank。
 */
__global__ void matrix_transpose_swizzle_kernel(const float* d_in, float* d_out,
                                                int width, int height)
{
    // XOR Swizzle 依赖 TILE_DIM 为 2 的幂次，才能保证 (c ^ r) 始终落在 [0, TILE_DIM - 1] 内不越界
    static_assert((TILE_DIM & (TILE_DIM - 1)) == 0, "TILE_DIM must be power of 2 for XOR swizzle");

    // 无需 +1 padding，保持整整齐齐的 32x32（4 KB，零额外共享内存开销）
    __shared__ float tile[TILE_DIM][TILE_DIM];

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // 阶段 1：全局内存按行合并读 -> 套用门牌规则 addr(row, col) = tile[row][col ^ row] 写入共享内存
    // 同一 Warp 内 row 固定、col=0..31 递增，col ^ row 是 0..31 的双射，覆盖全部 32 个不同 Bank，0 冲突
    for (int j = 0; j < TILE_DIM; j += TILE_BLOCK_ROWS)
    {
        if (x < width && (y + j) < height)
        {
            int row = threadIdx.y + j;
            int col = threadIdx.x;
            tile[row][col ^ row] = d_in[(y + j) * width + x];
        }
    }

    // 必须等待整个 Block 完成加载再交叉读取共享内存，不可置于条件分支内以免死锁
    __syncthreads();

    int out_x = blockIdx.y * TILE_DIM + threadIdx.x;
    int out_y = blockIdx.x * TILE_DIM + threadIdx.y;

    // 阶段 2：要写回转置后元素，即取逻辑 (r = threadIdx.x, c = threadIdx.y + j)，代入同一门牌规则 tile[r][c ^ r]
    // 同一 Warp 内 c 固定、r=0..31 递增，Bank 编号 (r*32 + (c^r)) % 32 = c^r 依然双射覆盖 0..31，0 冲突
    for (int j = 0; j < TILE_DIM; j += TILE_BLOCK_ROWS)
    {
        if (out_x < height && (out_y + j) < width)
        {
            int r = threadIdx.x;
            int c = threadIdx.y + j;
            d_out[(out_y + j) * height + out_x] = tile[r][c ^ r];
        }
    }
}

/* ============================================================
 *  主机辅助函数
 * ============================================================ */

void matrix_transpose_cpu(const float* in, float* out, int width, int height)
{
    for (int row = 0; row < height; row++)
    {
        for (int col = 0; col < width; col++)
        {
            out[col * height + row] = in[row * width + col];
        }
    }
}

void print_matrix_corner(const float* mat, int width, int height,
                          const char* label, int n)
{
    printf("%s (%dx%d, 左上角 %dx%d):\n", label, height, width, n, n);
    for (int row = 0; row < n && row < height; row++)
    {
        printf("  ");
        for (int col = 0; col < n && col < width; col++)
        {
            printf("%8.4f ", mat[row * width + col]);
        }
        printf("...\n");
    }
}

/* ============================================================
 *  主函数
 * ============================================================ */

int main(void)
{
    printf("\n");
    printf("=============================================================\n");
    printf("     Day 4: 矩阵转置 - 错误处理与调试基础                     \n");
    printf("=============================================================\n\n");

    print_device_info();

    int num_elements = MATRIX_ROWS * MATRIX_COLS;
    size_t bytes = num_elements * sizeof(float);

    printf("[主机] 矩阵尺寸: %d x %d (%.2f MB)\n",
           MATRIX_ROWS, MATRIX_COLS, bytes / (1024.0 * 1024.0));

    /* --------------------------------------------------------
     *  第一步：分配主机内存（带错误检查）
     * -------------------------------------------------------- */
    printf("\n[主机] 分配主机内存 ...\n");

    float* h_in = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    float* h_out_ref = (float*)malloc(bytes);

    // 防御性编程：检查所有指针是否分配成功
    if (h_in == NULL || h_out == NULL || h_out_ref == NULL)
    {
        fprintf(stderr, "[错误] 主机内存分配失败！请检查系统内存是否充足。\n");
        // 释放已分配的内存，避免泄漏
        free(h_in); free(h_out); free(h_out_ref);
        return EXIT_FAILURE;
    }
    printf("[主机] 主机内存分配成功。\n");

    /* --------------------------------------------------------
     *  第二步：初始化数据
     * -------------------------------------------------------- */
    printf("[主机] 初始化输入矩阵 ...\n");
    srand((unsigned int)time(NULL));

    // 使用模式初始化，使转置结果容易验证
    // in[row][col] = row * width + col，转置后 out[col][row] 应该等于相同的值
    for (int row = 0; row < MATRIX_ROWS; row++)
    {
        for (int col = 0; col < MATRIX_COLS; col++)
        {
            h_in[row * MATRIX_COLS + col] = (float)(row * MATRIX_COLS + col);
        }
    }

    print_matrix_corner(h_in, MATRIX_COLS, MATRIX_ROWS, "[主机] 输入矩阵 ", 4);

    /* --------------------------------------------------------
     *  第三步：分配设备内存（使用 CUDA_SAFE_CALL 宏）
     * -------------------------------------------------------- */
    printf("\n[主机] 分配设备内存 ...\n");

    float* d_in = NULL;
    float* d_out = NULL;

    // CUDA_SAFE_CALL 宏会自动检查 cudaMalloc 的返回值
    // 如果失败，会打印错误信息（文件名、行号、错误描述）并终止程序
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_in, bytes));
    printf("[主机] 设备内存 d_in 分配成功: %zu bytes\n", bytes);

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_out, bytes));
    printf("[主机] 设备内存 d_out 分配成功: %zu bytes\n", bytes);

    /* --------------------------------------------------------
     *  第四步：数据传输 H2D
     * -------------------------------------------------------- */
    printf("\n[主机] 数据传输 H2D ...\n");
    GpuTimer timer_h2d;
    gpu_timer_init(&timer_h2d);
    gpu_timer_start(&timer_h2d);

    CUDA_SAFE_CALL(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    gpu_timer_stop(&timer_h2d);
    gpu_timer_print(&timer_h2d, "H2D 数据传输 ");

    /* --------------------------------------------------------
     *  第五步：启动 Kernel（带调试版本）
     * -------------------------------------------------------- */
    dim3 block_dim(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid_dim(
        (MATRIX_COLS + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X,
        (MATRIX_ROWS + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y
    );

    printf("\n[主机] Kernel 配置: Grid(%d,%d), Block(%d,%d)\n",
           grid_dim.x, grid_dim.y, block_dim.x, block_dim.y);

    // 先运行调试版本（只打印少量信息）
    printf("\n[主机] 运行调试版本 Kernel（观察线程行为）...\n");
    matrix_transpose_kernel_debug<<<grid_dim, block_dim>>>(d_in, d_out, MATRIX_COLS, MATRIX_ROWS);
    // CHECK_KERNEL_ERROR() 内部已调用 cudaDeviceSynchronize()，可确保 printf 刷盘并捕获异步错误，无需重复同步
    CHECK_KERNEL_ERROR();
    printf("[主机] 调试 Kernel 完成。\n");

    // 再运行正式版本（计时）
    printf("\n[主机] 运行正式版本 Kernel ...\n");
    GpuTimer timer_kernel;
    gpu_timer_init(&timer_kernel);
    gpu_timer_start(&timer_kernel);

    matrix_transpose_kernel<<<grid_dim, block_dim>>>(d_in, d_out, MATRIX_COLS, MATRIX_ROWS);

    gpu_timer_stop(&timer_kernel);
    CHECK_KERNEL_ERROR();
    gpu_timer_print(&timer_kernel, "转置 Kernel");

    /* --------------------------------------------------------
     *  第六步：数据传输 D2H
     * -------------------------------------------------------- */
    printf("\n[主机] 数据传输 D2H ...\n");
    GpuTimer timer_d2h;
    gpu_timer_init(&timer_d2h);
    gpu_timer_start(&timer_d2h);

    CUDA_SAFE_CALL(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    gpu_timer_stop(&timer_d2h);
    gpu_timer_print(&timer_d2h, "D2H 数据传输 ");

    /* --------------------------------------------------------
     *  第七步：验证结果
     * -------------------------------------------------------- */
    printf("\n[主机] CPU 参考计算 ...\n");
    CpuTimer timer_cpu;
    cpu_timer_init(&timer_cpu);
    cpu_timer_start(&timer_cpu);
    matrix_transpose_cpu(h_in, h_out_ref, MATRIX_COLS, MATRIX_ROWS);
    cpu_timer_stop(&timer_cpu);
    cpu_timer_print(&timer_cpu, "CPU 转置 ");

    printf("\n[主机] 验证 GPU 结果 ...\n");
    int is_correct = compare_float_arrays(h_out, h_out_ref, num_elements, TOLERANCE);

    print_matrix_corner(h_out, MATRIX_ROWS, MATRIX_COLS, "[主机] 转置结果 ", 4);

    /* --------------------------------------------------------
     *  优化对比：Shared Memory 合并写 vs +1 Padding vs XOR Swizzle
     * -------------------------------------------------------- */
    printf("\n[主机] 运行 Shared Memory 分块转置优化对比 ...\n");
    dim3 tile_block(TILE_DIM, TILE_BLOCK_ROWS);
    dim3 tile_grid(
        (MATRIX_COLS + TILE_DIM - 1) / TILE_DIM,
        (MATRIX_ROWS + TILE_DIM - 1) / TILE_DIM
    );

    // 清零输出缓冲区，防止残留上一次正确结果掩盖当前 Kernel 的 bug
    CUDA_SAFE_CALL(cudaMemset(d_out, 0, bytes));
    GpuTimer timer_smem, timer_padded, timer_swizzle;
    gpu_timer_init(&timer_smem);
    gpu_timer_init(&timer_padded);
    gpu_timer_init(&timer_swizzle);

    gpu_timer_start(&timer_smem);
    matrix_transpose_shared_kernel<0><<<tile_grid, tile_block>>>(d_in, d_out, MATRIX_COLS, MATRIX_ROWS);
    gpu_timer_stop(&timer_smem);
    CHECK_KERNEL_ERROR();
    CUDA_SAFE_CALL(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    int smem_ok = compare_float_arrays(h_out, h_out_ref, num_elements, TOLERANCE);

    CUDA_SAFE_CALL(cudaMemset(d_out, 0, bytes));
    gpu_timer_start(&timer_padded);
    matrix_transpose_shared_kernel<1><<<tile_grid, tile_block>>>(d_in, d_out, MATRIX_COLS, MATRIX_ROWS);
    gpu_timer_stop(&timer_padded);
    CHECK_KERNEL_ERROR();
    CUDA_SAFE_CALL(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    int padded_ok = compare_float_arrays(h_out, h_out_ref, num_elements, TOLERANCE);

    // 每次启动前清零输出缓冲，确保 XOR Swizzle 的验证结果独立可靠
    CUDA_SAFE_CALL(cudaMemset(d_out, 0, bytes));
    gpu_timer_start(&timer_swizzle);
    matrix_transpose_swizzle_kernel<<<tile_grid, tile_block>>>(d_in, d_out, MATRIX_COLS, MATRIX_ROWS);
    gpu_timer_stop(&timer_swizzle);
    CHECK_KERNEL_ERROR();
    CUDA_SAFE_CALL(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    int swizzle_ok = compare_float_arrays(h_out, h_out_ref, num_elements, TOLERANCE);

    printf("  [对比] 朴素转置(非合并写)       : %.4f ms\n", gpu_timer_get_elapsed_ms(&timer_kernel));
    printf("  [对比] Shared Mem(无 padding)   : %.4f ms (%s)\n",
           gpu_timer_get_elapsed_ms(&timer_smem), smem_ok ? "通过" : "失败");
    printf("  [对比] Shared Mem(+1 padding)   : %.4f ms (%s)\n",
           gpu_timer_get_elapsed_ms(&timer_padded), padded_ok ? "通过" : "失败");
    printf("  [对比] Shared Mem(XOR Swizzle)  : %.4f ms (%s)\n",
           gpu_timer_get_elapsed_ms(&timer_swizzle), swizzle_ok ? "通过" : "失败");
    is_correct = is_correct && smem_ok && padded_ok && swizzle_ok;
    gpu_timer_destroy(&timer_smem);
    gpu_timer_destroy(&timer_padded);
    gpu_timer_destroy(&timer_swizzle);

    /* --------------------------------------------------------
     *  第八步：故意触发一个错误（教学演示）
     * -------------------------------------------------------- */
    printf("\n=============================================================\n");
    printf("     错误处理演示（教学目的）                                 \n");
    printf("=============================================================\n\n");

    printf("[教学] 下面演示如何捕获和处理 CUDA 错误 ...\n\n");

    // 演示 1: 捕获 cudaMemcpy 方向错误
    printf("[演示 1] 尝试用错误的方向进行 cudaMemcpy ...\n");
    cudaError_t err_test;

    // 故意使用错误的方向：应该用 DeviceToHost，但这里用 HostToDevice
    // 注意：这不是致命错误，cudaMemcpy 会返回错误码但不会崩溃
    err_test = cudaMemcpy(h_out, d_out, 10, cudaMemcpyHostToDevice);
    if (err_test != cudaSuccess)
    {
        printf("  [捕获成功] 预期错误: %s\n", cudaGetErrorString(err_test));
        printf("  [说明] 将设备指针作为 HostToDevice 的目标是无效的\n");
    }
    // 清除错误状态，避免影响后续操作
    cudaGetLastError();

    // 演示 2: 检查 Kernel 配置是否合法
    printf("\n[演示 2] 检查 Kernel 启动配置的合法性 ...\n");
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("  设备最大 Block 维度: (%d, %d, %d)\n",
           prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("  当前配置 Block 维度: (%d, %d, 1)\n", BLOCK_SIZE_X, BLOCK_SIZE_Y);
    if (BLOCK_SIZE_X <= prop.maxThreadsDim[0] && BLOCK_SIZE_Y <= prop.maxThreadsDim[1])
    {
        printf("  [检查通过] 当前配置在设备限制范围内\n");
    }
    else
    {
        printf("  [检查失败] 当前配置超出设备限制！\n");
    }

    /* --------------------------------------------------------
     *  性能总结
     * -------------------------------------------------------- */
    printf("\n");
    printf("=============================================================\n");
    printf("                        性能总结                              \n");
    printf("=============================================================\n");
    printf("  矩阵尺寸        : %d x %d\n", MATRIX_ROWS, MATRIX_COLS);
    printf("  GPU Kernel      : %.4f ms\n", gpu_timer_get_elapsed_ms(&timer_kernel));
    printf("  CPU 计算        : %.4f ms\n", cpu_timer_get_elapsed_ms(&timer_cpu));
    printf("  结果验证        : %s\n", is_correct ? "通过 " : "失败 ");
    printf("=============================================================\n");

    /* --------------------------------------------------------
     *  知识点总结
     * -------------------------------------------------------- */
    printf("\n");
    printf("=============================================================\n");
    printf("                        知识点总结                            \n");
    printf("=============================================================\n");
    printf("  1. 转置索引: out[col*H + row] = in[row*W + col]\n");
    printf("  2. 读取合并: 同一 Warp 线程连续读取 -> 高效\n");
    printf("  3. 写入非合并: 同一 Warp 线程跨行写入 -> 低效\n");
    printf("  4. CUDA_SAFE_CALL: 包裹所有 CUDA API 调用\n");
    printf("  5. CHECK_KERNEL_ERROR: 同步并检查 Kernel 错误\n");
    printf("  6. Kernel printf: 可用于简单调试（需同步）\n");
    printf("  7. 防御性编程: 检查所有分配和边界\n");
    printf("=============================================================\n");
    printf("\n");

    /* --------------------------------------------------------
     *  释放资源
     * -------------------------------------------------------- */
    CUDA_SAFE_CALL(cudaFree(d_in));
    CUDA_SAFE_CALL(cudaFree(d_out));
    free(h_in); free(h_out); free(h_out_ref);
    gpu_timer_destroy(&timer_h2d);
    gpu_timer_destroy(&timer_kernel);
    gpu_timer_destroy(&timer_d2h);
    cpu_timer_destroy(&timer_cpu);

    printf("[主机] 资源已释放，程序正常退出。\n\n");
    return is_correct ? 0 : 1;
}
