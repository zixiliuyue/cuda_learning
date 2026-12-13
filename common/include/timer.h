/******************************************************************************
 * @file    timer.h
 * @brief   CUDA GPU 事件计时器与主机 CPU 高精度计时器
 * @details 提供两套互补的计时封装：
 *          1. GpuTimer：基于 CUDA Event，用于测量 GPU Kernel 执行时间
 *             和设备内存传输时间（自动处理 GPU 异步流，不受 CPU 调度干扰）。
 *          2. CpuTimer：基于单调挂钟时钟（C++ 下为 std::chrono::steady_clock，
 *             纯 C 下为 clock_gettime/timespec_get/clock 兜底），用于测量主机端
 *             CPU 参考计算耗时，不依赖 CUDA 设备、不引入驱动同步开销，也不会被
 *             GPU 异步流排队状态干扰。
 *
 * @note    GpuTimer 要求系统中至少有一个可用的 CUDA 设备；
 *          CpuTimer 仅使用主机端时钟，可在无 GPU 环境下独立使用。
 * @author  CUDA 30天学习项目
 * @date    2026-07-18
 ******************************************************************************/

#ifndef TIMER_H
#define TIMER_H

#include <stdio.h>
#include <cuda_runtime.h>
#include "cuda_utils.h"

#ifdef __cplusplus
#include <chrono>
extern "C" {
#else
#include <time.h>
#endif

/**
 * @struct GpuTimer
 * @brief  GPU 计时器结构体
 *
 * @field  start_event   CUDA 开始事件标记
 * @field  stop_event    CUDA 结束事件标记
 * @field  is_running    标记计时器是否正在运行（防止重复启动）
 */
typedef struct {
    cudaEvent_t start_event;   /**< 记录开始时刻的 CUDA 事件 */
    cudaEvent_t stop_event;    /**< 记录结束时刻的 CUDA 事件 */
    int is_running;            /**< 计时器状态：0=停止, 1=运行中 */
} GpuTimer;

/**
 * @brief  初始化 GPU 计时器
 * @param  timer  指向 GpuTimer 结构体的指针
 * @return void
 *
 * @details 创建两个 CUDA Event 对象，用于标记开始和结束时间点。
 *          CUDA Event 是轻量级的 GPU 时间戳，创建开销极小。
 */
static inline void gpu_timer_init(GpuTimer* timer)
{
    if (timer == NULL) return;

    timer->is_running = 0;

    // 创建 CUDA Event，使用默认标志（0）
    // CUDA Event 会在创建时自动与当前设备关联
    CUDA_SAFE_CALL(cudaEventCreate(&(timer->start_event)));
    CUDA_SAFE_CALL(cudaEventCreate(&(timer->stop_event)));
}

/**
 * @brief  销毁 GPU 计时器，释放 CUDA Event 资源
 * @param  timer  指向 GpuTimer 结构体的指针
 * @return void
 *
 * @note   程序结束前应调用此函数，避免 CUDA Event 资源泄漏
 */
static inline void gpu_timer_destroy(GpuTimer* timer)
{
    if (timer == NULL) return;

    CUDA_SAFE_CALL(cudaEventDestroy(timer->start_event));
    CUDA_SAFE_CALL(cudaEventDestroy(timer->stop_event));
    timer->is_running = 0;
}

/**
 * @brief  开始计时
 * @param  timer  指向 GpuTimer 结构体的指针
 * @return void
 *
 * @details 在当前 CUDA 流中记录一个开始事件。
 *          由于 CUDA 的异步特性，此事件会在流中之前的所有操作完成后才触发。
 */
static inline void gpu_timer_start(GpuTimer* timer)
{
    if (timer == NULL) return;

    // 标记计时器为运行状态
    timer->is_running = 1;

    // 在当前 CUDA 流中记录开始事件
    // 这会自动等待流中之前的所有操作完成
    CUDA_SAFE_CALL(cudaEventRecord(timer->start_event, 0));
}

/**
 * @brief  停止计时
 * @param  timer  指向 GpuTimer 结构体的指针
 * @return void
 */
static inline void gpu_timer_stop(GpuTimer* timer)
{
    if (timer == NULL || !timer->is_running) return;

    // 在当前 CUDA 流中记录结束事件
    CUDA_SAFE_CALL(cudaEventRecord(timer->stop_event, 0));

    timer->is_running = 0;
}

/**
 * @brief  获取计时结果（毫秒）
 * @param  timer  指向 GpuTimer 结构体的指针
 * @return double  经过的时间，单位为毫秒（ms）
 *
 * @details 此函数会自动同步两个事件，确保 GPU 上所有操作已完成后再计算时间差。
 *          如果计时器尚未停止，会先等待 stop_event 完成。
 */
static inline double gpu_timer_get_elapsed_ms(GpuTimer* timer)
{
    if (timer == NULL) return 0.0;

    float elapsed_ms = 0.0f;

    // cudaEventSynchronize 阻塞主机线程，直到 stop_event 在 GPU 上被记录
    // 这确保了我们测量的时间段内，GPU 上的所有工作都已完成
    CUDA_SAFE_CALL(cudaEventSynchronize(timer->stop_event));

    // 计算两个事件之间的时间差，单位为毫秒
    // 此函数在设备端有专门的硬件支持，精度很高
    CUDA_SAFE_CALL(cudaEventElapsedTime(&elapsed_ms, timer->start_event, timer->stop_event));

    return (double)elapsed_ms;
}

/**
 * @brief  获取计时结果（秒）
 * @param  timer  指向 GpuTimer 结构体的指针
 * @return double  经过的时间，单位为秒（s）
 */
static inline double gpu_timer_get_elapsed_sec(GpuTimer* timer)
{
    return gpu_timer_get_elapsed_ms(timer) / 1000.0;
}

/**
 * @brief  打印计时结果（带格式化输出）
 * @param  timer       指向 GpuTimer 结构体的指针
 * @param  operation   操作描述字符串（如 "Kernel 执行 "、 "内存传输 "）
 * @return void
 *
 * @example
 *          GpuTimer timer;
 *          gpu_timer_init(&timer);
 *          gpu_timer_start(&timer);
 *          my_kernel<<<grid, block>>>(...);
 *          gpu_timer_stop(&timer);
 *          gpu_timer_print(&timer, "MyKernel");
 */
static inline void gpu_timer_print(GpuTimer* timer, const char* operation)
{
    double ms = gpu_timer_get_elapsed_ms(timer);
    printf("[计时] %-30s : %10.4f ms  (%10.6f s)\n", operation, ms, ms / 1000.0);
}

/* ============================================================================
 *  CpuTimer：主机端单调时钟计时器（用于 CPU 计算与主机参考实现）
 * ============================================================================ */

/**
 * @struct CpuTimer
 * @brief  CPU 计时器结构体
 *
 * @field  start_ns    开始时刻的单调时钟时间戳（纳秒）
 * @field  stop_ns     结束时刻的单调时钟时间戳（纳秒）
 * @field  is_running  计时器状态：0=停止, 1=运行中
 */
typedef struct {
    long long start_ns;   /**< 开始时刻的单调时钟时间戳（纳秒） */
    long long stop_ns;    /**< 结束时刻的单调时钟时间戳（纳秒） */
    int is_running;       /**< 计时器状态：0=停止, 1=运行中 */
} CpuTimer;

/**
 * @brief  获取主机端单调时钟当前时间戳（纳秒）
 * @return long long  单调递增纳秒时间戳
 */
static inline long long _cpu_timer_now_ns(void)
{
#ifdef __cplusplus
    std::chrono::steady_clock::duration elapsed =
        std::chrono::steady_clock::now().time_since_epoch();
    return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
#elif defined(__unix__) || defined(__APPLE__)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + (long long)ts.tv_nsec;
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) == TIME_UTC) {
        return (long long)ts.tv_sec * 1000000000LL + (long long)ts.tv_nsec;
    }
    return 0LL;
#else
    return (long long)((double)clock() * 1e9 / (double)CLOCKS_PER_SEC);
#endif
}

/**
 * @brief  初始化 CPU 计时器
 * @param  timer  指向 CpuTimer 结构体的指针
 */
static inline void cpu_timer_init(CpuTimer* timer)
{
    if (timer == NULL) return;
    timer->start_ns = 0LL;
    timer->stop_ns = 0LL;
    timer->is_running = 0;
}

/**
 * @brief  销毁 CPU 计时器并重置状态
 * @param  timer  指向 CpuTimer 结构体的指针
 *
 * @note   CpuTimer 不持有 CUDA 或系统句柄，此函数仅重置字段以保持与
 *         GpuTimer 一致的生命周期写法。
 */
static inline void cpu_timer_destroy(CpuTimer* timer)
{
    if (timer == NULL) return;
    timer->start_ns = 0LL;
    timer->stop_ns = 0LL;
    timer->is_running = 0;
}

/**
 * @brief  开始 CPU 计时
 * @param  timer  指向 CpuTimer 结构体的指针
 */
static inline void cpu_timer_start(CpuTimer* timer)
{
    if (timer == NULL) return;
    timer->is_running = 1;
    timer->stop_ns = 0LL;
    timer->start_ns = _cpu_timer_now_ns();
}

/**
 * @brief  停止 CPU 计时
 * @param  timer  指向 CpuTimer 结构体的指针
 */
static inline void cpu_timer_stop(CpuTimer* timer)
{
    if (timer == NULL || !timer->is_running) return;
    timer->stop_ns = _cpu_timer_now_ns();
    timer->is_running = 0;
}

/**
 * @brief  获取 CPU 计时结果（毫秒）
 * @param  timer  指向 CpuTimer 结构体的指针
 * @return double  经过的时间，单位为毫秒（ms）
 */
static inline double cpu_timer_get_elapsed_ms(const CpuTimer* timer)
{
    if (timer == NULL) return 0.0;
    long long end_ns = timer->is_running ? _cpu_timer_now_ns() : timer->stop_ns;
    if (end_ns <= timer->start_ns) return 0.0;
    return (double)(end_ns - timer->start_ns) / 1e6;
}

/**
 * @brief  获取 CPU 计时结果（秒）
 * @param  timer  指向 CpuTimer 结构体的指针
 * @return double  经过的时间，单位为秒（s）
 */
static inline double cpu_timer_get_elapsed_sec(const CpuTimer* timer)
{
    return cpu_timer_get_elapsed_ms(timer) / 1000.0;
}

/**
 * @brief  打印 CPU 计时结果（与 gpu_timer_print 格式一致）
 * @param  timer      指向 CpuTimer 结构体的指针
 * @param  operation  操作描述字符串（如 "CPU 转置 "）
 */
static inline void cpu_timer_print(const CpuTimer* timer, const char* operation)
{
    double ms = cpu_timer_get_elapsed_ms(timer);
    printf("[计时] %-30s : %10.4f ms  (%10.6f s)\n", operation, ms, ms / 1000.0);
}

#ifdef __cplusplus
}
#endif

#endif /* TIMER_H */
