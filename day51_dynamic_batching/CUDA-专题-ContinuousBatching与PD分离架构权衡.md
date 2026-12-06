# CUDA 核心专题：Continuous Batching 与 PD 分离架构权衡

> 关联：[Day 51 README](./README.md) · 上游显存：[Day 50 PagedAttention 全景](../day50_paged_attention/CUDA-专题-LLM推理显存管理全景与PagedAttention.md) · 下游排队论：[Day 56 服务化与过载保护](../day56_inference_serving/CUDA-进阶专题-LLM服务化排队论显存抢占与过载保护.md)  
> 定位：第十阶段核心锚点——量化迭代级调度收益、建立 TTFT/TPOT/ITL/Goodput 四维 SLA，并深入 Prefill-Decode（PD）分离的互连带宽与配比权衡。

---

## 一、迭代级调度（Iteration-Level Scheduling）的数学增益

静态批处理必须等批内最长请求结束才能释放槽位。设批内 $B$ 个请求的输出长度 $L_1, \dots, L_B$ i.i.d.，其无效空转率由**顺序统计量**决定：

$$\text{Waste}_{\text{static}}(B) = 1 - \frac{E[L]}{E\big[\max(L_1, \dots, L_B)\big]}$$

- **均匀分布** $U(1, L_{\max})$：$E[\max] = \frac{B}{B+1} L_{\max}$，$B=32$ 时浪费 **48.4%**；
- **真实 LLM 长尾分布**（短回复与千行代码混排）：$B=32$ 时 $E[\max]/E[L]$ 达 **4× ~ 8×**，高达 **75%~87%** 的槽位在空转陪跑！

### Orca / vLLM 的「选择性批处理（Selective Batching）」如何落地？
连续批处理中，同一迭代步内不同请求处于不同位置（有的 Prefill、有的 Decode 第 500 步），无法按常规 `[B, T, D]` 堆叠。核心解法是 **Ragged Tensor 扁平化**：
1. **Non-Attention 层（Linear / RMSNorm / SwiGLU / LM Head）**：无视请求边界，把全部新 token 压扁为 2D `[total_tokens, d]` 丢进单次 cuBLAS GEMM，**零 Padding**；
2. **Attention 层**：交给 **FlashAttention `varlen` / PagedAttention Kernel**，按 `cu_seqlens` 与 `block_table` 分请求并行算完再拼回 2D。

```python
# 迭代级调度主循环核心骨架（Ragged Packing + Token Budget）
def schedule_one_step(running, waiting, kv_pool, token_budget):
    scheduled, tokens_used = [], 0
    # 1. 优先推进正在 Decode 的请求（若显存耗尽则 LIFO 抢占队尾）
    for req in list(running):
        while not kv_pool.can_append(req):
            victim = running.pop()                  # 抢占最新请求释放物理块
            kv_pool.free(victim); waiting.appendleft(victim)
        kv_pool.append_slot(req)
        scheduled.append((req, 1)); tokens_used += 1
    # 2. 剩余 Token 预算吸收新请求 Prefill（支持 Chunked Prefill 切块）
    while waiting and tokens_used < token_budget:
        req = waiting[0]
        chunk = min(req.remaining_prefill, token_budget - tokens_used)
        if not kv_pool.can_allocate(req, chunk): break
        kv_pool.allocate(req, chunk)
        scheduled.append((req, chunk)); tokens_used += chunk
        if req.remaining_prefill == chunk: running.append(waiting.popleft())
    return pack_ragged_batch(scheduled)             # 输出扁平 [total_tokens] + cu_seqlens
```

---

## 二、核心 SLA 指标体系：TTFT / TPOT / ITL / Goodput

| 指标 | 精确定义 | 决定阶段 | 典型 SLO（对话） |
| :--- | :--- | :---: | :---: |
| **TTFT** | Time To First Token：$t_{\text{first}} - t_{\text{arrive}}$（排队 + Prefill） | Prefill + Queue | 0.2s ~ 2.0s |
| **TPOT** | Time Per Output Token（请求均值）：$\frac{t_{\text{end}} - t_{\text{first}}}{N_{\text{out}} - 1}$ | Decode 均值 | 15ms ~ 50ms |
| **ITL** | Inter-Token Latency（逐字间隔分布）：$\{t_i - t_{i-1}\}_{i=2}^{N_{\text{out}}}$ | Decode 抖动 | P99 < 80~100ms |
| **Goodput** | **同时满足 TTFT 与 TPOT/ITL SLO** 的有效请求/token 吞吐 | 全局商业指标 | 核心优化目标 |

> **TPOT 的均值欺骗**：生成 100 字，前 99 步均 20 ms，中间被长 Prefill 卡住 500 ms → **TPOT 仅 24.8 ms**（看似健康），但 **ITL P99 = 500 ms**（肉眼明显卡壳）。压测必须以 **Goodput + P99 TTFT + P99 ITL** 为准绳，而非裸吞吐。

```text
  单卡有效吞吐 (Goodput, tok/s/GPU)
    ▲
    │    ╭───────────╮  ← SLO 边界内最优工作点（商业价值最高）
    │   ╱  可行域     ╲
    │  ╱ (TTFT & TPOT  ╲  ← 强行加 Batch 推高裸吞吐，但 TPOT 违约
    │ ╱   同时达标)     ╲    Goodput 断崖式归零！
    └────────────────────┴──────────────────► 单用户流畅度 (tok/s/user = 1000/TPOT)
                         SLO 最低流畅度红线 (如 20 tok/s)
```

---

## 三、共部署（Colocation）为何天生互斥？

即使开启 Chunked Prefill，Prefill 与 Decode 挤在同一组 GPU 上仍有三重结构性冲突（DistServe, OSDI'24）：
1. **算力/延迟干扰**：Prefill 吃满 Tensor Core 拉长 Decode 单步耗时；调小 Chunk 保护 TPOT 又拖慢长 Prompt 的 TTFT；
2. **显存零和博弈**：Prefill 瞬时激活大，Decode 需海量 KV 撑大 Batch，共享 HBM 压低最大并发；
3. **最优并行度相反**：Prefill 算力饱和后增大 TP 只增 AllReduce 损耗，偏好 **小 TP + 多 DP**；Decode 受限于带宽与 KV 容量，偏好 **大 TP** 或 MoE 下的 **大 EP（如 EP32/64）+ 大 Batch**。

---

## 四、Prefill-Decode（PD）分离：Splitwise / DistServe / Mooncake

大规模集群普遍将两阶段解耦到独立资源池，中间通过高速互连传输 KV Cache：

```text
Request ──► [Prefix-Aware Router] ──► [Prefill Pool: 小TP/高算力卡, 专攻 TTFT]
                                              │  KV 逐层流水线异步传输 (NVLink / RDMA)
                                              ▼
Client  ◄── SSE 流式吐字 ◄─────────── [Decode Pool: 大TP/大EP/高带宽卡, 零干扰高吞吐]
```

### 1. 决定生死的带宽账：KV 传输耗时 vs Prefill 计算耗时

以 **Llama-3-70B**（FP16 KV = **320 KB/tok**）处理 **10,000-token Prompt**（总 KV = **3.2 GB**，4×H100 Prefill ~280 ms）为例：

| 互连介质 | 有效单向带宽 | 传 3.2 GB KV 耗时 | 占 Prefill 比例 | 工程结论 |
| :--- | :---: | :---: | :---: | :--- |
| **NVLink 4.0（机内）** | ~400 GB/s | **~8 ms** | 2.8% | 极佳，几乎无感 |
| **IB NDR 400G RDMA** | ~45 GB/s（单卡）/ 180 GB/s（4卡） | **71 ms / 18 ms** | 6%~25% | **生产主力**（逐层流水可掩盖） |
| **100G RoCE / 以太网** | ~10 GB/s（单卡） | **~320 ms** | >100% | 需配合 FP8 KV 或 MLA 压缩 |
| **10G TCP 网络** | ~1 GB/s | **~3,200 ms** | 灾难退化 | **绝对不可用** |

> **Layer-wise Pipelined KV Transfer**：P 节点算完第 $l$ 层立刻通过 GPUDirect RDMA 异步推出该层 KV，同时 GPU 继续算第 $l+1$ 层。只要单层传输 $\le$ 单层 Prefill，暴露延迟压缩至仅剩最后一层（< 1 ms）！

### 2. PD 节点配比公式（$N_P : N_D$）与选型边界

设平均输入/输出长度 $S_{\text{in}}, S_{\text{out}}$，单卡 P/D 有效吞吐 $R_P, R_D$，稳态守恒要求：

$$\frac{N_P}{N_D} = \frac{S_{\text{in}}}{S_{\text{out}}} \cdot \frac{R_D}{R_P}$$

- **RAG / 长文总结**（$S_{\text{in}} \gg S_{\text{out}}$）：常配 **3P1D ~ 4P1D**；
- **深度思考 / CoT（如 R1）**（$S_{\text{out}} \gg S_{\text{in}}$）：常配 **1P3D ~ 1P6D**。

| 场景 | 推荐方案 | 理由 |
| :--- | :---: | :--- |
| **单机 1~8 卡 / 无 RDMA / 宽松 SLO** | **共部署 + Chunked Prefill** | 避免资源切碎、零 KV 传输损耗，搭便车性价比最高 |
| **多机集群 + RDMA + 长文(>16K) + 严苛 SLO** | **PD 分离** | Goodput 提升 **2×~4×**，且支持 P/D 异构选卡与独立并行度 |

### 三大代表性 PD 分离架构速览

| 代表系统 | 核心侧重点 | 关键创新 |
| :--- | :--- | :--- |
| **Splitwise (ISCA'24)** | 微软云集群异构降本 | P 节点用高算力 H100、D 节点用高显存带宽性价比卡，按 Prompt 阶段分池 |
| **DistServe (OSDI'24)** | Goodput 数学最优解 | 自动求解 P/D 独立并行度（TP/PP）与最优配比，针对 TTFT/TPOT 双 SLO 联合寻优 |
| **Mooncake (FAST'25)** | 以 KVCache 为中心的超大规模生产架构 | 池化全集群 GPU/CPU/SSD 形成分布式 KV Store，打通 Prefix Cache、PD 分离与预测性过载拒流 |

---

## 五、高频面试深挖 Q&A

1. **Q：Mooncake（Kimi 架构）相比普通 PD 分离强在哪？**  
   **A**：它以 **全局分布式 KVCache 池（Mooncake Store）** 为中心，把闲置 CPU DRAM/SSD/GPU 显存池化共享；新请求命中历史前缀直接 RDMA 拉取跳过 Prefill，把 Prefix Cache 与 PD 分离合二为一。
2. **Q：PD 分离下，如果 D 节点显存满了，P 节点算完的 KV 怎么防死锁？**  
   **A**：采用 **预留握手 + Pull 拉取协议**（如 NIXL）：路由前先向目标 D 节点锁定目标 KV Block 配额，水位超限即在入口排队拦截，绝不让 P 节点盲算导致 KV 积压 OOM。
3. **Q：为什么 PD 异构部署（P 用 H100/H800，D 用 H20 等高显存带宽比卡）更省钱？**  
   **A**：P 节点买的是 **TFLOPS/$**，D 节点买的是 **TB/s/$ 与 GB/$**。H20 算力低但拥有 96GB/141GB HBM3 与 4.0 TB/s 带宽，专职 Decode 可大幅压低单位百万 token 推理成本。
