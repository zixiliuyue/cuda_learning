# Day 93: AI 生成 CUDA 代码审阅与排错靶场（Code Review Lab）

> 🔍 **AI 时代学 CUDA 最核心的落地能力**：AI 能秒写几十行 Kernel，但也极其擅长写出“能过编译，却会在特定输入下死锁、越界或掉速 10 倍”的代码。本天通过 4 个真实对照案例，帮你练就肉眼审查 + `compute-sanitizer` 抓虫的实战直觉。

## 审阅 AI CUDA 代码的 6 项硬核清单

1. **同步栅栏是否全员可达**：`__syncthreads()` 绝不能放在 `if (tid < n)` 或任何非全 Block 一致的分岔分支内。
2. **是否存在写写/读写竞态**：多个线程更新同一个全局输出指针或共享单元时，必须有树形归约、`atomicAdd` 或明确互斥。
3. **边界与非对齐输入**：测试长度故意用**非 Block 大小、非 4 整数倍的素数**（如本天 `TEST_N = 1009`）；强转 `float4*` 必须同时检查指针 16 字节对齐和尾部残余元素。
4. **异步错误检查**：Kernel 发射本身不返回错误码，必须跟 `cudaGetLastError()`（或测试阶段配 `cudaDeviceSynchronize()`）。
5. **真并发 vs 假并行**：警惕 AI 在 Kernel 里写 `for (int i = 0; i < n; ++i)` 却忘记按 `tid` 分片（每个线程重复算一遍全量数据）。
6. **访存模式与 Bank Conflict**：Warp 内 `threadIdx.x` 是否对应最内层连续内存维度？共享内存转置是否加了 `+1` Padding？

---

## 使用 `compute-sanitizer` 自动抓虫（真机调试必备）

```bash
# 1. 编译通过的修复版本（默认）
cd day93_ai_code_review_lab && bash build.sh
compute-sanitizer --tool memcheck ./build/ai_code_review_lab
compute-sanitizer --tool racecheck ./build/ai_code_review_lab
compute-sanitizer --tool synccheck ./build/ai_code_review_lab

# 2. 若想观察反例 Kernel 的报错，编译时加上 -DENABLE_BUGGY_DEMO=1 再在源码中调用 bad_* Kernel
nvcc -g -lineinfo -DENABLE_BUGGY_DEMO=1 -I ../common/include src/main.cu -o buggy_lab
```

## 验收标准

1. 默认构建下 4 个修复案例全部校验通过（重点是用素数长度 `1009` 与错位指针 `d_in + 1` 验证）。
2. 在真机下分别运行 `--tool memcheck / racecheck / synccheck`，输出 `0 errors`。
