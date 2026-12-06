# CUDA 核心专题：LLM 推理显存管理全景与 PagedAttention

> 关联：[Day 50 README](./README.md) · 底层 CUDA Kernel：[Day 94 PagedAttention CUDA](../day94_paged_attention_cuda/README.md) · 下游调度：[Day 51 Continuous Batching 与 PD 分离](../day51_dynamic_batching/CUDA-专题-ContinuousBatching与PD分离架构权衡.md)  
> 定位：第十阶段核心锚点——打通「碎片证明 → 逻辑/物理块表映射 → Copy-on-Write → Prefix Caching（Hash / RadixTree）→ Chunked Prefill」五大生产机制。

---

## 一、内部 vs 外部碎片证明：为何连续预分配浪费 >70% 显存？

传统引擎按 `max_seq_len` 预分配连续 KV 空间，同时引发三类浪费：
1. **预留浪费**：`<EOS>` 位置不可预知，按 `max_seq_len` 锁死显存，浪费率 $1 - \frac{E[L]}{L_{\max}}$（ShareGPT 中位长度 ~400，若 `max_seq_len=4096`，浪费达 **85%+**）；
2. **内部碎片**：即便分桶扩容，向上取整尾部仍平均浪费 **25%~35%**；
3. **外部碎片（下界证明）**：若改用变长连续分配（如 Buddy / First-Fit），不同长度请求随机释放后产生不可合并空洞。设最大/最小请求长度比为 $R = L_{\max}/L_{\min}$，**Robson (1974) 定理**证明任意在线连续分配器在最坏情况下至少需要 $\Omega(\log R)$ 倍于活跃总需求的显存才能避免 OOM——空闲总量够大却凑不出连续块。

### PagedAttention 的碎片理论边界

启动时将可用 KV 显存静态切分为等大物理块池（每块固定 $B_s$ 个 token，vLLM 默认 $B_s=16$）：
- **外部碎片 = 0%**：所有物理块完全同构，任意空闲块可挂载给任意逻辑位置；
- **内部碎片严格有界**：仅发生在每个序列的最后一块，浪费 $\in [0, B_s - 1]$，均值 $\frac{B_s - 1}{2}$：

$$\text{内部碎片率} = \frac{(B_s - 1)/2}{E[L]} \xrightarrow{B_s=16,\; E[L]=512} \mathbf{1.46\%}$$

> **$B_s$ 工程权衡**：过小（1~4）会拉长 Block Table、破坏 128B 缓存行合并访存；过大（64~128）则放大尾部碎片并粗化前缀缓存粒度。**$B_s=16$ 或 $32$** 是兼顾合并访存与低碎片的甜点（Hopper FA3 常用 32/64 对齐 TMA）。

---

## 二、逻辑块到物理块映射与张量物理布局

全生命周期零 `cudaMalloc`，靠 GPU 常驻 `block_table` 完成「逻辑连续、物理分散」映射：

```text
Seq_A (长度 38 tokens, block_size = 16)
  Logical Block 0 [tok  0..15] ──┐
  Logical Block 1 [tok 16..31] ──┼──► block_table[Seq_A] = [ 7, 2, 11 ]
  Logical Block 2 [tok 32..37] ──┘                           │  │   │
                                                             ▼  ▼   ▼
物理 KV 池: [P0][P1][P2: A_blk1][P3]...[P7: A_blk0]...[P11: A_blk2 (6/16)]...
```

写入新 token（逻辑位置 `pos`）时仅需传标量 `slot_mapping`：
```python
physical_blk_id = block_table[seq_id][pos // block_size]
physical_slot   = physical_blk_id * block_size + (pos % block_size)
```
读取时，PagedAttention Kernel（详见 [Day 94 CUDA Kernel 剖析](../day94_paged_attention_cuda/README.md)）**绝不先 `gather` 回连续张量**，而是直接按 `block_table` 跳转发射向量化加载；其 Key 物理布局为 5D `[num_blocks, n_kv, d_h // x, block_size, x]`（`x = 16 / sizeof(dtype)` 保 16B 对齐），Value 为 `[num_blocks, n_kv, d_h, block_size]`。

---

## 三、写时复制（Copy-on-Write, CoW）：Parallel Sampling 与 Beam Search 零拷贝

在并行采样（`n=8`）或束搜索（`beam_width=4`）中，多条分支共享长 Prompt 及历史前缀。PagedAttention 为每个物理块维护**引用计数 `ref_count[phys_id]`**：

```text
1. Prefill 完成 fork 出 Sample_1 / Sample_2：
   Sample_1: [P7, P2, P11] ──┐
                             ├──► P7(ref=2), P2(ref=2), P11(ref=2, 已填 6/16)  ★ 零拷贝！
   Sample_2: [P7, P2, P11] ──┘

2. Decode 下一步各自写入 P11[6]：检测到 ref_count(P11) == 2 > 1 ──► 触发 CoW！
   • 为 Sample_2 分配新块 P15(ref=1)，块内拷贝 P15 ← P11（单块仅几 KB，不碰 P7/P2）
   • P11.ref_count 降为 1；Sample_2 块表更新为 [P7, P2, P15]
   • 淘汰分支时仅对所有块 ref_count -= 1，归零即回收空闲池（Beam Search 省显存达 55%！）
```

### CoW 块分配器核心逻辑（零锁、$O(1)$ 引用计数）

```python
def append_slot_cow(seq, block_pool):
    """为序列追加 1 个 token 槽位，若末块共享则触发 Copy-on-Write"""
    if seq.num_tokens % block_pool.block_size == 0:
        seq.block_table.append(block_pool.alloc_free_block())      # 恰好需要新物理块
        return None
    last_blk = seq.block_table[-1]
    if block_pool.ref_count[last_blk] > 1:                         # 写时复制触发！
        new_blk = block_pool.alloc_free_block()
        block_pool.ref_count[last_blk] -= 1
        seq.block_table[-1] = new_blk
        return (last_blk, new_blk)                                 # 批收集后单次 copy_blocks Kernel 拷贝
    return None
```

> **批量拷贝优化**：单层单个物理块（Llama-3-8B 仅 64 KB）单独调 `cudaMemcpyAsync` 启动开销过高，vLLM 将同一迭代步触发的全部 `(src_blk, dst_blk)` 对打包，用单个 `copy_blocks` CUDA Kernel 一次性并行搬完所有层（H100 上耗时 < 10 $\mu$s）。

---

## 四、自动前缀缓存（Automatic Prefix Caching）：Hash Block vs Radix Tree

多轮对话、System Prompt、Few-shot 与 Agent 工具调用中，跨请求存在 **70%~95%** 前缀重叠。因果掩码保证「块 $k$ 的 KV 仅严格依赖前缀 $t_0 \dots t_{(k+1)B_s-1}$」，催生两大跨请求复用方案：

### 1. vLLM 链式块哈希（Hash-based Block Reuse）
对每个**已写满**的物理块计算链式哈希作为全局键：
$$\text{hash}_k = \text{Hash}\big(\text{hash}_{k-1},\; \text{tokens}[k B_s : (k+1) B_s],\; \text{lora\_id}\big)$$
- 新请求按 $B_s$ 切块查表，命中即直接挂载物理块并 `ref_count += 1`，**完全跳过该段 Prefill**；
- 请求结束后 `ref_count` 归零的块**不擦除**，转入 **LRU 驱逐队列**充当二级缓存，仅在显存紧缺时按最久未使用驱逐。

### 2. SGLang 基数树（RadixAttention）
用压缩前缀树显式组织缓存 KV，边存 token 片段与物理槽位，驱逐时天然只删叶子节点保公共根：

```text
                    [Root]
                      │ "You are an expert..." (System Prompt, 512 tok)
          ┌───────────┴───────────┐
  "Turn 1: 解释 CUDA"      "Turn 1: 写一段 Triton"
          │                       │ (ref=0, 留树待复用或 LRU 驱逐)
   "Turn 2: 举个例子"
```

| 维度 | vLLM Block Hash APC | SGLang RadixAttention |
| :--- | :--- | :--- |
| **匹配粒度** | 整块对齐（如 16 tok，尾部残块不缓存） | 精细到 `page_size=1` 或任意块大小 |
| **查找与维护** | $O(S/B_s)$ 哈希查表，常数极低 | $O(S)$ 树遍历 + 边分裂，支持动态分支 |
| **调度协同** | 独立于 FCFS 调度 | 原生 **Cache-Aware 调度**（优先跑同前缀防抖动） |

> **工程铁律**：System Prompt 开头若塞入 1 个动态时间戳，会导致全链哈希雪崩失效！**静态内容放最前，动态变量放末尾**。

---

## 五、分块预填充（Chunked Prefill）：消灭 Prefill 引发的 Decode 卡顿

当 32 个 Decode 请求（单步 15 ms）正平稳吐字，突然涌入一条 8,192-token 长 Prompt（整算需 350 ms），直接算 Prefill 会令全部在线用户卡死 350 ms（ITL P99 爆表）。**Chunked Prefill（Sarathi / vLLM V1 默认）** 按固定 token 预算（如 $C=512$）切分长 Prefill，并与 Decode 混合组批（Piggybacking）：

```text
传统割裂执行： [======= 8192-tok Prefill (350ms) =======] ← Decode 停摆！ [Dec x32 (15ms)]
Chunked 混排： [Chunk0(480)+Dec32 (24ms)] [Chunk1(480)+Dec32 (24ms)] ... ← 全程平滑无毛刺！
```

- **算术强度红利**：原本 32 个 Decode 远低于 H100 拐点 $B^* \approx 345$（算力闲置 90%）；搭便车塞入 480 个 Prefill token 后，线性层总输入 $M = 512 > B^*$，**顺手在原本纯等权重带宽的时间里把 Prefill 算完**，吞吐反升 **1.3× ~ 2×**；
- **隐藏代价（KV 重读）**：将长度 $S$ 切为 $K=S/C$ 块，第 $k$ 块算 Attention 需重读前 $k-1$ 块的 KV，总额外 KV 读流量 $\propto \frac{S^2}{2C}$。因此 $C$ 不宜过小（H100 常用 **$C \in [512, 2048]$**）。

### 生产级混合组批 Token 预算公式
在 vLLM V1 的统一调度器中，每步总 token 预算为 $B_{\text{tok}}$（`max_num_batched_tokens`）：
1. 优先把全部 $N_{\text{dec}}$ 个活跃 Decode 请求各分配 1 个 token（保证低 ITL）；
2. 将剩余预算 $B_{\text{rem}} = B_{\text{tok}} - N_{\text{dec}}$ 分配给队首未完成的 Prefill 请求（按 `min(remaining_prompt_tokens, B_rem)` 切块）；
3. 如此即可在单一迭代中同时保持 **Decode 零停摆** 与 **Prefill 持续推进**，且所有请求统一走同一套 Attention / GEMM 路径。

> **多级 KV 显存扩展（HBM → Host DRAM → NVMe / 分布式池）**：当单卡 HBM 仍不足以缓存海量长会话前缀时，工业界（LMCache / vLLM Offloading / Mooncake Store）将 PagedAttention 的逻辑-物理映射延伸至主机锁页内存乃至远程 RDMA 内存池，把「被 LRU 驱逐的冷前缀块」异步卸载到 CPU RAM，下次命中时经 PCIe/RDMA 预取回 HBM，以极低硬件成本将有效 Prefix Cache 容量放大 **10× ~ 50×**。

---

## 六、高频面试深挖 Q&A

1. **Q：物理块分散存储，不会破坏 GPU 合并访存（Coalescing）吗？**  
   **A**：不会。分散只发生在**块间**，而**单块内部（16 tok × $d_h$）完全连续且 128B 对齐**，Warp 加载单块时显存事务 100% 合并；跨块仅多一次 L1/Constant 查 `block_table`（开销 < 2%）。
2. **Q：开启 Prefix Caching 什么时候反而变慢？**  
   **A**：全随机无重叠 Prompt（命中率 < 5%）白交哈希与树锁开销，或 KV 极度紧缺导致刚写入即被驱逐（缓存抖动）。生产需监控 `prefix_cache_hit_rate` 决定开关。
3. **Q：既然 Chunked Prefill 已消除卡顿，为何大集群还要搞 PD 分离？**  
   **A**：Chunked Prefill 消除了 350ms 大毛刺，但依然把 Decode 基线延迟从 15ms 抬高到 25~35ms，且两阶段最优并行度冲突——长文高并发严苛 SLO 仍需 [Day 51 PD 分离](../day51_dynamic_batching/CUDA-专题-ContinuousBatching与PD分离架构权衡.md)。
