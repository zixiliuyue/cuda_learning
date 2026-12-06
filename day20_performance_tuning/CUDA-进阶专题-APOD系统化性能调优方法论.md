# CUDA 进阶专题：APOD 系统化性能调优方法论

> **前置基础**：向量加法四版本与有效带宽计算见 [./README.md](./README.md)。本文建立 NVIDIA **APOD 闭环方法论**、基于 Nsight Compute 的 **三维瓶颈分诊矩阵**，以及消除 90% 虚假加速的 **微基准测试卫生（Micro-benchmark Hygiene）**。

---

## 1. NVIDIA APOD 闭环流程

```
[A] Assess 评估      ──► nsys 找全局热点，Amdahl 定律定上限（占 5% 的 Kernel 优化到 0 也仅快 5%）
       │
[P] Parallelize 并行 ──► 暴露足量 Grid (>= 2~4x SM)，优先复用 cuBLAS / cuDNN / CUB
       │
[O] Optimize 优化    ──► ncu 定位 Memory / Compute / Latency 唯一主瓶颈，逐项消 Stall + 验精度
       │
[D] Deploy 部署      ──► 端到端多流/显存/多尺寸压测 ──► 未达 SLA 返回 Assess
```

---

## 2. Memory / Compute / Latency 三维瓶颈分诊矩阵

打开 Nsight Compute（`ncu --set full`）首看 **SOL%**：`Memory SOL >= 60%` 属 **Memory-Bound**；否则若 `Compute SOL >= 60%` 属 **Compute-Bound**；两者都低则属最隐蔽的 **Latency-Bound**。进一步按头号 Warp Stall Reason 对症下药：

| 瓶颈类型 | NCU 头号 Stall Reason | 物理根因 | 高杠杆优化手段 |
|---|---|---|---|
| **Memory-Bound** | `stall_long_scoreboard` | 等 L2/DRAM 返回 | 合并访问、`float4`、Shared Memory 复用、算子融合、降精度 (FP16/BF16) |
| **Memory (片内)** | `stall_short_scoreboard` | 等 Shared/SFU 返回 | +1 Padding / Swizzle 消 Bank Conflict |
| **Compute-Bound** | `stall_math_pipe_throttle` | 算术管线队列满 | 切 Tensor Core、`--use_fast_math`、位运算替整除 `%`/`/` |
| **Latency-Bound** | `stall_not_selected` / 低活跃 Warp | Occupancy 过低或尾部波次 | `__launch_bounds__` 控寄存器、调 Grid/Block 避 Wave Quantization |
| **Latency (同步)** | `stall_barrier` / `stall_drain` | 负载不均干等 `__syncthreads` | 消分支发散、Warp 协作、`cp.async` 重叠访存与计算 |

> **关键认知**：**高 Occupancy $\ne$ 高性能**。只要活跃 Warp 足以按 Little's Law 隐藏延迟，牺牲部分 Occupancy 换取更多寄存器做 Register Blocking（如 CUTLASS 在 25%~50% Occupancy 跑满 95% Tensor Core）反而更快。

---

## 3. 微基准测试卫生（Micro-benchmark Hygiene）

### (1) L2 Cache Flush：消除最常见的“虚高带宽”
RTX 4090 拥有 **72 MB L2**、H100 拥有 **50 MB L2**。循环连跑同一小张量时，第 2~50 次迭代全在 **4000 GB/s 的 L2 Cache 里空转**，完全测不到真实 DRAM 带宽！必须在每次计时前冲刷一块 `> 2x L2` 的缓冲区：

```cpp
int l2_bytes = 0;
cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0);
size_t flush_sz = std::max<size_t>(l2_bytes * 2, 128ULL << 20);
void* d_flush = nullptr; cudaMalloc(&d_flush, flush_sz);

for (int i = 0; i < N_ITERS; ++i) {
    cudaMemsetAsync(d_flush, i & 0xff, flush_sz, stream); // 1. 冲刷 L2（不计入时间）
    cudaEventRecord(start, stream);
    my_kernel<<<grid, block, 0, stream>>>(...);           // 2. 测冷 L2 单次真实耗时
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms[i], start, stop);            // 3. 取中位数 Median + P99
}
```

### (2) CUDA Event vs CPU Wall Clock & 时钟锁定
- **CUDA Event**：GPU 硬件打点，测纯 Kernel 执行；但会掩盖小 Kernel（$< 10\,\mu\text{s}$）的 Host Launch 延迟，评估端到端发射开销必须用 `std::chrono` + 末尾同步（小 Kernel 瓶颈靠 [Day 92 CUDA Graph](../day92_cuda_graph/README.md) 解）。
- **锁频防热节流**：`nvidia-smi -lgc 1800,1800` 锁定可持续 SM 基频消除 Boost 抖动，测完务必 `nvidia-smi -rgc` 恢复。
- **防死代码消除（DCE）**：确保计算结果真正写回全局内存，否则 `ptxas` 会把空跑循环直接优化没。

---

## 4. 黄金剖析命令与面试深挖 Q&A

```powershell
nsys profile --stats=true -o timeline .\app.exe                    # 宏观时间线：找同步气泡/CPU瓶颈
ncu --set full --launch-skip 1 --launch-count 2 -o rep .\app.exe   # 微观剖析：跳过预热只采 2 次
```

- **Q1：为何 108 SM 的 GPU 上把 `gridDim` 从 108 改为 109，耗时可能暴涨近 2 倍？**
  A：**Wave Quantization（波次量化）**。若每 SM 驻留 1 Block，108 个刚好 1 波跑完；109 个被迫切成 2 波，第 2 波 107 个 SM 全空转，有效吞吐腰斩。
- **Q2：NCU 显示 Compute=25%、Memory=25%，但 Occupancy=90%，瓶颈在哪？**
  A：多半是 **严重分支发散**、**全局原子热点串行化**、频繁 `__syncthreads()`，或极端非合并访问撑爆 L1 Sector 却没打满 DRAM 通道。
- **Q3：为何 `float4` 向量化有时反而略慢？**
  A：单线程暂存 4 个 float 会推高寄存器用量，一旦跨过硬件分配阶梯（如 32→40），每 SM 活跃 Block 数可能减半，需用 `__launch_bounds__` 权衡。

---

**关联学习**：[Day 07 合并访问](../day07_coalesced_access/README.md) · [Day 08 Occupancy](../day08_occupancy/README.md) · [Day 35 Nsight 剖析](../day35_nsight_profiling/README.md) · [Day 92 CUDA Graph](../day92_cuda_graph/README.md)
