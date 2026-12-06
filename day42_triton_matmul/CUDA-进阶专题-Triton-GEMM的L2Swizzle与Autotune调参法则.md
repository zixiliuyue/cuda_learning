# CUDA 进阶专题：Triton GEMM 的 L2 Swizzle、硬件预算模型与 Autotune 调参法则

> 关联主线：[Day 42 实践说明](./README.md) · 前置背景：[Day 06 Tiled GEMM](../day06_tiled_matmul/README.md) · [Day 13 cuBLAS](../day13_cublas/README.md) · [Day 41 Triton 编译器幕后](../day41_triton_intro/CUDA-专题-Triton编译器幕后与Block级编程心法.md) · 延伸阅读：[Day 45 Fused MLP](../day45_triton_fused_mlp/CUDA-进阶专题-Fused-MLP前反向融合不对称性解析.md) · [Day 83 CUTLASS](../day83_cutlass/README.md)

[README](./README.md) 已实现了分块 GEMM 的基本骨架与 `@triton.autotune` 入门用法。但在真实评测中，朴素写出来的 Triton GEMM 往往只有 cuBLAS 性能的 50%~60%，而加上正确的 **L2 Cache Swizzling**、符合 SM 硬件预算的 **Config 空间设计** 以及针对瘦长矩阵的 **Split-K / Persistent 策略** 后，可以直接冲到 cuBLAS 的 **85%~95%+**。本文定量拆解这三项核心调优法则。

---

## 一、为什么朴素 2D Grid 会打穿 L2 Cache？定量剖析 Group-M Swizzle

假设矩阵乘 $C[M,N] = A[M,K] \times B[K,N]$ 被切成 $9 \times 9$ 个输出子块，GPU 上同时并发执行 **9 个 Program**（一个 Wave）。对比两种 `pid` 映射顺序下的 HBM/L2 数据加载量：

```
【方案 A：朴素行主序 Row-Major】          【方案 B：Group-M Swizzle (GROUP_M = 3)】
  N 方向 (9 个 B 列块)                      N 方向 (9 个 B 列块)
  ┌───┬───┬───┬───┬───┬───┬───┬───┬───┐    ┌───┬───┬───┬───┬───┬───┬───┬───┬───┐
M │ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │  M │ 0 │ 3 │ 6 │...│   │   │   │   │   │
方 ├───┼───┼───┼───┼───┼───┼───┼───┼───┤  方 ├───┼───┼───┼───┼───┼───┼───┼───┼───┤
向 │ 9 │10 │11 │...│   │   │   │   │   │  向 │ 1 │ 4 │ 7 │...│   │   │   │   │   │
  ├───┼───┼───┼───┼───┼───┼───┼───┼───┤    ├───┼───┼───┼───┼───┼───┼───┼───┼───┤
  │...│   │   │   │   │   │   │   │   │    │ 2 │ 5 │ 8 │...│   │   │   │   │   │
  └───┴───┴───┴───┴───┴───┴───┴───┴───┘    └───┴───┴───┴───┴───┴───┴───┴───┴───┘
  并发 9 块需读：1 条 A 行 + 9 条 B 列       并发 9 块需读：3 条 A 行 + 3 条 B 列
  总读取条数 = 1 + 9 = 10 条                总读取条数 = 3 + 3 = 6 条（L2 压力直降 40%！）
```

### 物理机制与数学收益

- **行主序的 L2 抖动（Thrashing）**：当 `N` 较大时，写完第一行全部 `num_pid_n` 个子块需要把整个矩阵 `B` 从头到尾扫一遍。等调度到第二行（`pid=9`）再次需要 `B` 的第 0 列时，它早已被刚才扫过的 `B` 的其他列从 L2 Cache（通常 40~80 MB）中**驱逐淘汰（Evicted）**，导致每一行都要从片外 HBM 重新全量读取 `B`！
- **Group-M Swizzle（超块重排）**：把连续 `GROUP_M` 行（通常取 `8`）打包成一个 Super-Group，在 Group 内部改为**列优先**发射：
  ```python
  pid = tl.program_id(axis=0)
  num_pid_m = tl.cdiv(M, BLOCK_M)
  num_pid_n = tl.cdiv(N, BLOCK_N)
  num_pid_in_group = GROUP_M * num_pid_n
  group_id = pid // num_pid_in_group
  first_pid_m = group_id * GROUP_M
  group_size_m = min(num_pid_m - first_pid_m, GROUP_M)  # 末尾残缺组边界保护！
  pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
  pid_n = (pid % num_pid_in_group) // group_size_m
  ```
- **定量结论**：对于同波次并发的 $P$ 个 Block，尽量让它们围成接近正方形的 $G \times (P/G)$ 区域，此时 L2 访存周长 $G + P/G$ 由均值不等式在 $G \approx \sqrt{P}$ 处取最小值，**实测在大尺寸 GEMM 上可将 L2 命中率从 ~40% 提升至 >80%，端到端提速 10%~25%**。

---

## 二、`BLOCK_M/N/K` × `num_warps` × `num_stages` 硬件资源预算模型

调优 Config 不是盲目暴力穷举，而是围绕 SM 的三项硬约束做**算术强度与占用率平衡**：

### 2.1 Tile 算术强度（Arithmetic Intensity）

单个 `BLOCK_M × BLOCK_N` 子块沿 K 维前进 `BLOCK_K` 时，从片外/L2 读取数据量为 $(B_M B_K + B_K B_N) \cdot s$ 字节（FP16 时 $s=2$），完成的乘加浮点运算量为 $2 B_M B_N B_K$ FLOPs：

$$\text{AI}_{\text{tile}} = \frac{2 B_M B_N B_K}{s(B_M B_K + B_K B_N)} = \frac{2}{s} \cdot \frac{B_M B_N}{B_M + B_N}$$

- **关键洞见**：Tile 的计算访存比**主要由 $B_M, B_N$ 决定**（$B_M=B_N=128$ 时 $\text{AI}=64$，若用 $256 \times 128$ 则高达 $85.3$），而 $B_K$ 主要影响单次 `tl.dot` 的指令发射效率与内层循环次数。

### 2.2 两大硬件天花板精确核算

| 硬件预算项 | 计算公式（FP16 输入 / FP32 累加） | 典型硬件上限（A100/H100） | 超限后果 |
| :--- | :--- | :--- | :--- |
| **共享内存（SMEM）** | $\text{num\_stages} \times (B_M B_K + B_K B_N) \times 2\text{B}$ | 164 KB (A100) / 228 KB (H100) | 直接编译失败，或每 SM 仅能驻留 1 个 CTA |
| **累加器寄存器** | $\frac{B_M \times B_N}{\text{num\_warps} \times 32} \text{ regs/thread}$（仅算 `acc`！） | **255 regs/thread**（硬上限） | **Register Spilling（溢出至本地显存）**，性能雪崩 |

**实战算例**：选 `BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, num_warps=8, num_stages=3`：
- 仅 FP32 `acc` 占每线程寄存器：$(128 \times 256) / (8 \times 32) = 128$ 个，加上地址、A/B 片段与流水线变量总计约 180~210 个，安全落在 255 以内！但若此时把 `num_warps` 误降为 `4`，仅 `acc` 就需要 **256 个寄存器**，必定触发灾难性溢出。
- SMEM 占用：$3 \times (128\times 64 + 64\times 256) \times 2\text{B} = 144\text{ KB}$，刚好塞进 A100 的 164 KB 单 CTA 预算；若盲目设 `num_stages=5` 则超限报错，或挤占导致 SM 并发 CTA 数从 2 掉到 1（Occupancy 减半反而变慢）。

### 2.3 经验 Config 黄金区间

- **大矩阵 Compute-Bound**（Prefill / 训练大 Batch）：大 Tile `128×256` / `128×128`，`BLOCK_K=64`（Hopper 可至 128），`num_warps=8`，`num_stages=3~4`。
- **小 M 瘦长矩阵 Memory-Bound**（LLM Decode `M=1~32`）：`BLOCK_M=16`（Tensor Core 最小 M 粒度），`BLOCK_N=64~128`，`BLOCK_K=32~64`，`num_warps=4`，`num_stages=4~5`。

---

## 三、`@triton.autotune` 工业实践与 Persistent / Split-K GEMM

### 3.1 `key` 选择与动态 Shape 爆炸陷阱

在 LLM 推理中，输入序列长度 `M` 每次请求都不同（如 137、138、139...）。如果照抄教程写 `@triton.autotune(configs=..., key=["M", "N", "K"])`，**每个新 `M` 都会触发长达数秒的全量 Config 试跑**，在线服务直接超时！

- **工业解法 1（Bucketize 量化 Key）**：在 Python Wrapper 中把 `M` 映射到离散桶（如 `m_bucket = triton.next_power_of_2(M)` 或按 64 取整）作为额外参数传入内核并只对 `key=["m_bucket", "N", "K"]` 做缓存。
- **工业解法 2（配置剪枝 `prune_configs_by`）**：在进入真实计时前，用 Python 钩子根据当前 `(M, N, K)` 过滤掉明显不合理的配置（如 `M=16` 时砍掉所有 `BLOCK_M >= 64` 的配置），把编译搜索开销砍掉 80%。
- **原子累加安全（`reset_to_zero`）**：若 Kernel 用 `tl.atomic_add` 向输出矩阵 `C` 累加（如 Split-K），必须在 `@triton.autotune(..., reset_to_zero=["c_ptr"])` 中声明，否则 Autotune 反复试跑多次会把 `C` 累加污染且改变测试行为。

### 3.2 超越基础 Grid：Split-K 与 Persistent GEMM

当遇到 **LLM Decode 阶段的瘦长矩阵**（例如 `M=16, N=4096, K=4096`）时，若按 `BLOCK_M=16, BLOCK_N=128` 切分，总共只有 $1 \times 32 = 32$ 个 Program，而 H100 有 **132 个 SM**——超过 75% 的 SM 在纯晒太阳（严重的 **Wave Quantization 浪涌空洞**）！

| 进阶并行策略 | 核心思路 | 适用场景 | 代价与权衡 |
| :--- | :--- | :--- | :--- |
| **Split-K GEMM** | 把 K 维也切成 `SPLIT_K` 份并发计算，增加 Grid 数量填满全部 SM | **小 M、小 N、大 K**（Decode GEMM / 权重梯度 `dW`） | 需 `atomic_add` 或两阶段规约写回 `C`，略增写开销 |
| **Persistent GEMM** | 固定启动 `grid = (num_sms,)` 个常驻 Program，每个 Program 内部用 `while` 循环动态认领多个输出 Tile | 消除尾部 Wave Quantization、复用跨 Tile 常量与 TMA 描述符（Hopper 标配） | 需在 Kernel 内显式做 Tile 索引步进与寄存器清零 |

---

## 四、高频面试追问

1. **为什么 Group-M Swizzle 在 `M、N` 都很小（例如 `512×512`）时加速不明显，但在 `4096×4096` 上收益巨大？**
   - 答：`512×512` 的 FP16 矩阵整个 `B` 只有 0.5 MB，远远小于 GPU 几十 MB 的 L2 Cache，无论怎么遍历都不会被驱逐；而 `4096×4096` 的 `B` 达 32 MB，接近或超过 L2 有效容量，行主序会不断触发 L2 驱逐，此时 Group-M 把并发访存局部化才能大幅提升 L2 命中率。
2. **增大 `num_stages` 一定能让 Triton GEMM 变快吗？**
   - 答：不一定。`num_stages` 每增加 1，共享内存消耗线性增加一个 `A+B` Tile。当 SMEM 超过单 SM 容量一半时，每个 SM 上能同时驻留的 CTA 数量（Occupancy）会减半，隐藏延迟的能力反而下降；超过硬件单 CTA 上限则直接编译失败。通常 3~5 是最优甜点。
3. **在生产部署中，如何避免 `@triton.autotune` 在线上推理时发生冷启动卡顿？**
   - 答：三步组合拳：① 把动态维（如 `M` / `seq_len`）做幂次或分桶离散化再放进 `key`；② 服务启动 Warmup 阶段针对所有预设桶和权重形状提前跑一遍并持久化 `TRITON_CACHE_DIR` 到本地磁盘或镜像中；③ 极其严苛的低延迟场景可直接把离线搜出的最优 Config 表固化为静态查找表（Heuristic Dispatch），线上彻底去掉 `@triton.autotune`。
4. **为什么在 LLM Decode（`M=1~16`）场景下，常规 2D Tiling GEMM 即使调满 `num_stages` 利用率也很低？**
   - 答：一是算术强度极低（受限于 HBM 权重读取带宽，处于 Memory-Bound 区）；二是输出的 `(M/BM) * (N/BN)` 子块总数远小于 GPU 的 SM 总数，导致大量 SM 闲置。引入 **Split-K**（沿 K 维并行切分读取权重）才能把全部 SM 发动起来打满 HBM 带宽。
