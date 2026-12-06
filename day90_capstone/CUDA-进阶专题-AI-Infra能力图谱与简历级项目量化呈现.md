# CUDA 进阶专题：AI Infra 能力图谱与简历级项目量化呈现

> 全程回顾见 [Day 90 README](./README.md) · 核心剖析工具见 [Day 35 Nsight](../day35_nsight_profiling/README.md) · [Day 79 训练 Profiling](../day79_train_profiling/README.md) · 推理核心实战 [Day 92 CUDA Graph](../day92_cuda_graph/README.md)

README 已按 13 个阶段盘点了课程产出与三个岗位 JD。但在真实 AI Infra 技术面试（尤其大厂中高级岗）中，面试官最反感的不是“没用过某框架”，而是**只会堆砌名词（FlashAttention、ZeRO、vLLM）、拿不出可复现的量化指标、讲不清性能为什么快以及天花板在哪里**。本文从招聘方视角给出四大赛道能力标尺、STAR 量化改写范式与面试高危避坑指南。

---

## 一、AI Infra 四大赛道能力深度标尺（L1 → L3）

| 赛道 | L1 入门级（能跑通） | L2 生产实战级（能调优、能扛岗） | L3 架构师级（能定系统边界） |
| :--- | :--- | :--- | :--- |
| **Kernel / 算子** | 手写 Tiled GEMM、Triton 融合算子并过精度校验 | 会用 `ncu` 算 **Roofline 算力/带宽占比**，消除 Bank Conflict、Register Spill 与非合并访存 | 精通 CuTe/CUTLASS Warp-Specialization、W4A16/FP8 原地反量化、异构芯片（Ascend/ROCm）底层移植 |
| **LLM 推理引擎** | 会部署 vLLM/TRT-LLM，懂 KV Cache 与 Batching | 精通 **CUDA Graph 分桶**、Chunked Prefill、Prefix Caching、量化精度对拍与 **TTFT/TPOT/P99 Goodput** 权衡 | 主导 PD 分离（Prefill-Decode Disaggregation）、MoE EP 大规模推理路由与自定义调度器架构 |
| **分布式训练** | 会用 Megatron/FSDP 跑起 3D 并行训练 | 会用 `nsys` / PyTorch Profiler 拆解 **MFU 损耗**，调优通信计算重叠、重计算与 FP8 数值稳定 | 主导万卡级拓扑规划、**ETTR / 异步 Checkpoint / 快恢复 RTO** 与自研弹性容错训练框架 |
| **集群与稳定性** | 会看 `nvidia-smi` 与基本 OOM 报错 | 能用 `dmesg` **Xid 码**、NCCL Flight Recorder、`compute-sanitizer` 独立定界软硬件故障 | 建设 RoCEv2 (PFC/ECN/DCQCN) 无损网络、Lustre/3FS 元数据治理与全链路自动化坏卡隔离 |

---

## 二、把课程/实战项目打磨成面试级 STAR 量化表述

### 2.1 四类不可反驳的硬核度量公式（面试必考口径）
1. **算子级（Kernel）**：必须报 **硬件利用率百分比**（而非仅报相对朴素代码的加速比）——
   - Memory-Bound 算子（Softmax / RMSNorm / Decode Attn）：$\text{有效带宽占比} = \frac{\text{总读写字节}}{\text{实测耗时} \times \text{GPU HBM 理论峰值}}$（如达 A100 2039 GB/s 的 **82%**）；
   - Compute-Bound 算子（GEMM / Prefill）：$\text{有效算力占比} = \frac{2MNK}{\text{实测耗时} \times \text{Tensor Core 峰值}}$，并对标 cuBLAS / FlashAttention-2。
2. **推理级（Serving）**：同时给出 **延迟 + 吞吐 + 显存 + 精度** 四维约束——例如 `TTFT P99 < 400ms`、`TPOT < 25ms`（40 tok/s）、并发 Goodput 提升 `X%`、PPL/MMLU 精度掉点 `< 0.3%`。
3. **训练级（Training）**：汇报 **MFU（Model FLOPs Utilization）**、弱/强扩展效率（Scaling Efficiency = $\frac{\text{N卡吞吐}}{N \times \text{单机吞吐}}$）与 **ETTR**（异步 Checkpoint 将存档阻塞从 `X min` 压至 `Y s`）。

### 2.2 简历改写对照：低信号“流水账” vs 高信号“量化 STAR”

| 常见低信号写法（易被秒拒） | 高信号量化改写范例（自带技术深度钩子） |
| :--- | :--- |
| “熟悉 CUDA 与 Triton，手写了 FlashAttention 和 PagedAttention，提升了性能。” | “基于原生 CUDA 实现 **PagedAttention Decode 算子**，引入 128-bit `float4` 向量化页表加载与 **Split-K FlashDecoding** 二阶段 LSE 归约；在 RTX 4090（`B=4, L=4096, GQA=8`）下将 SM 占用率从 18% 提至 74%，HBM 有效带宽达 **760 GB/s（峰值 75%）**，较朴素逐头实现提速 3.8×，与 PyTorch FP32 参考最大误差 `< 1e-4`。” |
| “用 vLLM 部署了大模型推理服务，做了量化和 CUDA Graph 优化，降低了延迟。” | “针对 70B 模型 Decode 阶段 `nsys` 暴露的 **CPU Launch Bound**（单步 420 个微秒级 Kernel 间隙占比 38%），设计共享内存池的 **Batch 分桶 CUDA Graph（1–256）** + W4A16 Marlin 量化；在保持 MMLU 精度掉点 `< 0.2%` 前提下，将 `B=16` TPOT 从 34ms 降至 **17.5ms**，单机吞吐提升 1.94×。” |
| “负责分布式训练优化，解决了 OOM 和训练慢的问题。” | “排查 256 卡 Megatron 训练 MFU 仅 31% 的瓶颈：经 `nsys` 与 `ethtool` 定位为 **DataLoader 小文件 MDS 阻塞 + 同步 Checkpoint 停顿**；迁移至 Mosaic MDS 分片与**两阶段异步 DCP 存档**后，将单次存档停顿由 8.5 分钟压至 **2.4 秒**，MFU 提至 47%，集群 ETTR 由 72% 升至 94%。” |

---

## 三、Benchmark 严谨性红线与面试六大“致命雷区”

### 严谨压测的 4 条底线（防面试官反问当场露馅）
- **计时必须用 `cudaEvent`（或 `triton.testing.do_bench`）**：严禁用无同步的 `time.time()` 测异步 Kernel；
- **必须包含 Warm-up + L2 Cache 清空**：测 Memory-Bound 算子不刷新 L2（如清空 64MB 缓冲）会测出虚假的超 HBM 带宽；
- **声明完整测试上下文**：GPU 型号、CUDA/PyTorch 版本、输入 Shape `(B, H, L, D)`、精度（FP16/BF16）与强基线（cuBLAS/FlashAttn/vLLM）；
- **先过数值对拍与 Sanitizer**：任何性能数字前必须经过 FP32 参考精度验证与 `compute-sanitizer` 零报错验收。

### 面试绝对要避开的 6 个 Red-Flag 雷区
1. **拿手写 CUDA 与未优化的 Python 循环比加速比**（声称“提速 500 倍”瞬间暴露缺乏工程常识；必须对比 PyTorch/cuBLAS/Triton 基线）。
2. **把 `nvidia-smi` 的 `GPU-Util` 当作算力利用率或 MFU**（`GPU-Util` 仅代表采样窗口内有任意 Kernel 在跑的时间占比，NCCL 死锁自旋也是 100%！）。
3. **只谈吞吐不谈延迟与精度**：推理优化绕开 TTFT/TPOT SLA 或量化不提校准集与精度回退指标。
4. **讲不清 Roofline 瓶颈方向**：被追问“为何融合这两个算子变快了”时答不出“减少了几次 GMEM 往返、算术强度提升多少”。
5. **把“调小 batch_size / 加大 timeout”当作 OOM 和 Hang 的终极方案**：缺乏显存构成拆解与 Flight Recorder / Xid 定界思维。
6. **简历写了万卡/多机却答不出基础拓扑**：连 `PIX/SYS`、NVLink 与 RDMA 的区别、或 TP 为何通常不跨机都讲不清楚。
