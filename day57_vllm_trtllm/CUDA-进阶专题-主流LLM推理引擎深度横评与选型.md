# CUDA 进阶专题：主流 LLM 推理引擎深度横评与选型

> 关联：[Day 57 README](./README.md) · 底座：[Day 50 PagedAttention](../day50_paged_attention/CUDA-专题-LLM推理显存管理全景与PagedAttention.md) · [Day 51 Continuous Batching 与 PD 分离](../day51_dynamic_batching/CUDA-专题-ContinuousBatching与PD分离架构权衡.md) · 下一篇：[Day 58 工程红线与 Benchmark](../day58_mini_llm_engine/CUDA-进阶专题-推理引擎工程红线与端到端Benchmark口径.md)

---

## 一、三大引擎核心架构演进全景

当代主力引擎 **vLLM（V1）**、**SGLang** 与 **TensorRT-LLM** 已超越早期「运行时派 vs 编译派」的简单二分，分化出截然不同的调度与内核哲学：

```text
[1. vLLM V1]   API Server ──ZMQ──► 独立 EngineCore (去 GIL，Persistent Batch 增量更新)
                                    ├─ 统一 Chunked Prefill 调度 + 块哈希 Prefix Cache
                                    └─ Piecewise CUDA Graph + torch.compile + FA3/FlashInfer

[2. SGLang]    Tokenizer  ──ZMQ──► Zero-Overhead Scheduler (CPU 提前一步规划，与 GPU 完全重叠)
                                    ├─ RadixAttention 基数树 + Cache-Aware 最长前缀优先调度
                                    └─ FlashInfer/FlashMLA + xgrammar 跳跃解码 (Jump-Forward)

[3. TRT-LLM]   Client   ──gRPC──► 纯 C++ Executor (微秒级调度，天然零 GIL)
                                    ├─ TRT 离线编译 / 新 PyTorch Backend (提速迭代并复用 TRT 核)
                                    └─ 原生 FMHA + CUTLASS FP8/NVFP4 + NVIDIA Dynamo/NIXL
```

---

## 二、七大核心维度深度横评矩阵

| 维度 | **vLLM (V1 引擎)** | **SGLang** | **TensorRT-LLM** |
| :--- | :--- | :--- | :--- |
| **调度器开销** | 进程隔离 + 持久化批状态，大幅砍掉 V0 Python 气泡，支持异步输出 | **Zero-Overhead 重叠调度**：CPU 预算下一步几乎 100% 掩盖调度开销，小模型高 QPS 领先 | **纯 C++ Executor**，零 Python GIL，微秒级调度与极稳 P99 |
| **KV 与前缀缓存** | PagedAttention + 链式块哈希 APC（默认 `block_size=16`） | **RadixAttention** 基数树（支持 `page_size=1/16`）+ **Cache-Aware 调度**防缓存抖动 | Paged KV + KV Cache Reuse + Host RAM 二级缓存卸载 |
| **核心算子内核** | 自动择优 **FA2/FA3、FlashInfer、FlashMLA** + Marlin/CUTLASS FP8 | 深度绑定 **FlashInfer、FA3、FlashMLA、DeepGEMM**（DeepSeek 新架构跟进最快） | NVIDIA 亲儿子：**定制 FMHA、CUTLASS FP8/NVFP4**，Hopper/Blackwell **Day-0 满血** |
| **Multi-LoRA** | **生态最强**（Punica/S-LoRA 融合核，支持动态热加载数百 LoRA） | 已支持 Multi-LoRA（持续完善） | 支持动态 LoRA（需预留显存池与最大 Rank，灵活度略逊） |
| **结构化输出** | 集成 **xgrammar / outlines / guidance** | **王牌**：自研 **xgrammar + 压缩 FSM 跳跃解码（Jump-Forward）**，固定 JSON 字段跳过多步前向 | 集成 **xgrammar / llguidance**，C++ 原生零拷贝 logits mask |
| **大规模 MoE / PD** | 支持 NIXL / LMCache / llm-d，社区生态最广 | **DeepSeek-V3/R1 大规模 EP + PD 分离标杆**（Mooncake/DeepEP 深度集成） | **NVIDIA Dynamo** 官方底座，发挥 GB200 NVL72 极限 |
| **生态与门槛** | **HF 新模型/VLM Day-0 支持**，`pip install` 开箱即用 | 头部模型性能拉满，代码极简清晰、二次开发友好 | 新 PyTorch Backend 大幅降低构建门槛，但深度定制成本仍偏高 |

---

## 三、两个核心工程分水岭

1. **受限解码（JSON Schema）的 Jump-Forward 加速**：传统 FSM 每步在 CPU 算 15 万维 bitmask 拖慢 30%~50%；**xgrammar** 离线预计算上下文无关掩码把单步开销压到 **< 40 $\mu$s**，SGLang 更通过 **Jump-Forward** 在遇到唯一合法固定串（如 `", "age": `）时一次跳过多步 Decode 直接批量塞入，甚至比自由生成更快。
2. **变长推理的 CUDA Graph 演化**：Decode 必须用 CUDA Graph 消灭百次 Launch 开销，但 Chunked Prefill 的动态变长 Attention 无法被静态全图捕获。**vLLM V1 采用 Piecewise CUDA Graph**（在变长 Attention 处切分，把其余 Linear/Norm/RoPE 段录成 Graph）；SGLang / TRT-LLM 对纯 Decode 按 Batch 档位录 Full Graph，混合步走动态路径。

---

## 四、生产环境选型决策树

- **选 vLLM (V1)**：托管多种 HF 开源模型 / 多模态 VLM / **Multi-LoRA 多租户**，最看重开箱即用与社区稳定性；
- **选 SGLang**：高频 **Agent 多轮调用、RAG 长前缀共享、JSON 结构化输出**，或部署 **DeepSeek MoE 大规模 EP / PD 分离**；
- **选 TensorRT-LLM (+ Dynamo)**：长期固定少数旗舰模型运行在 **H100/H200/B200** 上，追求极致 **FP8/NVFP4 峰值算力与最稳 P99**，且具备成熟 C++ 基础设施团队。

### 核心生产调优开关跨引擎速查表

| 优化开关 | **vLLM (V1)** | **SGLang** | **TensorRT-LLM** |
| :--- | :--- | :--- | :--- |
| **开启前缀缓存** | `--enable-prefix-caching`（V1 默认开启） | 默认开启 RadixAttention（`--disable-radix-cache` 关闭） | `enable_block_reuse: true` |
| **Chunked Prefill 预算** | `--max-num-batched-tokens 2048` | `--chunked-prefill-size 2048` | `enable_chunked_context: true` |
| **FP8 KV Cache** | `--kv-cache-dtype fp8` | `--kv-cache-dtype fp8_e4m3` | `kv_cache_dtype: fp8` |
| **结构化输出后端** | `--guided-decoding-backend xgrammar` | `--grammar-backend xgrammar`（自动跳跃解码） | `guided_decoding_backend: xgrammar` |

---

## 五、高频面试深挖 Q&A

1. **Q：vLLM V1 相比 V0 最大的三大架构变革是什么？**  
   **A**：（1）API/Tokenizer 与 `EngineCore` 彻底多进程 ZMQ 隔离去 GIL；（2）取消独立的 Prefill/Decode 阶段区分，统一抽象为 Chunked Prefill token 预算调度；（3）Worker 侧持久化批状态（Persistent Batch），每步仅传增删 Diff。
2. **Q：为何 SGLang RadixAttention 必须配 Cache-Aware 调度？**  
   **A**：显存仅够缓存 1 份前缀时，FCFS 交替跑前缀 A/B 请求会导致两份前缀反复互相 LRU 驱逐（缓存抖动，命中率归零）；Cache-Aware 聚类连续跑完同前缀（附防饥饿上限），命中率直拉近 100%。
3. **Q：TensorRT-LLM 推出 PyTorch Backend 是放弃编译优势吗？**  
   **A**：不是。它保留了最核心的 **C++ 融合算子库（FMHA/FP8/NVFP4）+ C++ Executor + CUDA Graph**，仅用 PyTorch 组织高层模型图，把数十分钟离线构建与漫长新模型适配压缩到极速迭代，同时保住近 100% 峰值性能。
