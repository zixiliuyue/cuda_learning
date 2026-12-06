# CUDA 进阶专题：LLM 服务化排队论、显存抢占与过载保护

> 关联：[Day 56 README](./README.md) · 上游调度：[Day 51 Continuous Batching 与 PD 分离](../day51_dynamic_batching/CUDA-专题-ContinuousBatching与PD分离架构权衡.md) · 显存分页：[Day 50 PagedAttention](../day50_paged_attention/CUDA-专题-LLM推理显存管理全景与PagedAttention.md)

---

## 一、排队论直觉：为什么 LLM 负载一过 75% 尾延迟就雪崩？

LLM 请求耗时与输出长度强相关且呈**重尾分布**（几字简答与千行代码混排），直接撞上两条排队论铁律：

### 1. Little's Law 与 KV 显存容量硬上限
稳态下活跃并发数 $L = \lambda W$（到达率 $\times$ 平均驻留时间）。设单实例可用 KV 显存 $C_{\text{KV}}$、请求平均生命周期长度 $\bar{S}_{\text{life}} \approx S_{\text{in}} + \frac{1}{2} S_{\text{out}}$，则防死锁的理论最大 QPS 为：

$$\lambda_{\max} \le \frac{C_{\text{KV}}}{M_{\text{kv\_per\_tok}} \cdot \bar{S}_{\text{life}} \cdot W}$$

**死亡螺旋**：突发流量推高 $L$ → Decode 变慢拉长 $W$ → $L = \lambda W$ 反推积压暴增 → KV 打满触发高频抢占 → $W$ 指数恶化，吞吐暴跌。

### 2. M/G/1 队列（Pollaczek-Khinchine 公式）揭示方差灾难
平均排队等待时间 $W_q$ 与服务时间平方变异系数 $C_v^2 = \text{Var}(T_s)/E[T_s]^2$ 线性挂钩：

$$W_q = \frac{\rho}{1 - \rho} \cdot \frac{1 + C_v^2}{2} \cdot E[T_s]$$

固定耗时服务 $C_v^2=0$（系数 0.5）；而真实 LLM 负载 **$C_v^2 \in [3, 10]$**——同样 $\rho=85\%$ 利用率下，排队等待放大 **4× ~ 11×**！因此严苛 P99 TTFT 服务必须把稳态利用率锁在 **$\rho \le 70\% \sim 75\%$**。

---

## 二、KV 耗尽抢占博弈：Swap vs Recompute 盈亏平衡数学

因输出长度未知，运行中总可能出现物理块池耗尽（KV Exhaustion）。调度器需抢占低优（通常 LIFO 最新进来的）请求释放物理块，并在后续用 **Swap（换出至 CPU Pinned RAM）** 或 **Recompute（丢弃并按「原 Prompt+已生成」重算 Prefill）** 恢复：

$$T_{\text{swap}}(S) \approx \frac{2 \cdot S \cdot M_{\text{kv}}}{\text{BW}_{\text{PCIe}}} + T_{\text{dma}}, \qquad T_{\text{recomp}}(S) \approx \frac{2 N_{\text{params}} \cdot S + 2 L d \cdot S^2}{C_{\text{eff}}}$$

以 **Llama-3-8B**（$N=8\text{B},\; M_{\text{kv}}=128\text{ KB/tok},\; L=32, d=4096$）在 H100（有效算力 $C_{\text{eff}}\approx 600\text{ TFLOPS}$）上核算：
- **Recompute 斜率**：$\approx \mathbf{26.7\ \mu\text{s/tok}}$（$S=4096$ 约 **111 ms**）；
- **Swap 斜率（独享 PCIe 5.0 x16 ≈ 48 GB/s）**：$\approx \mathbf{5.3\ \mu\text{s/tok}}$（约 **22 ms**）；
- **Swap 斜率（8 卡机多卡争抢 Root Complex，实测单卡 ~6 GB/s）**：$\approx \mathbf{42.7\ \mu\text{s/tok}}$（约 **175 ms**，**反比重算更慢！**）。

| 对比维度 | Swap (CPU Offload) | Recompute (丢弃重算) |
| :--- | :--- | :--- |
| **GQA/MLA + 中短上下文** | PCIe 争抢下常比重算慢，且占几十 GB Pinned RAM | **vLLM V1 默认首选**：零 CPU 内存开销、可搭 Chunked Prefill 便车 |
| **MHA 大 KV / 超长文 ($S > 16\text{K}$)** | **明显胜出**（规避 $O(S^2)$ 注意力重算爆炸） | $S^2$ 二次项导致重算耗时剧增 |

---

## 三、三道过载保护防线与前缀感知路由

```text
突发流量 ─► [1. Prefix-Aware 路由] ─► [2. Token 预算准入] ─► [3. 水位抢占 & SSE 断连回收]
              一致哈希粘滞 + 过载溢出     max_num_batched_tokens   KV>95% 拒新 Prefill / HTTP 429
```

1. **Token 预算准入控制**：绝不只限 `max_num_seqs`（10 个 32K 请求就打爆显存），必须联动 **`max_num_batched_tokens`**（保 ITL）与 **KV 水位安全垫**（新 Prefill 准入需满足 `free_blocks > prompt_blocks + 5%~10% reserve`，防刚准入即抢占震荡）。
2. **SSE 流式背压与僵尸请求清理**：客户端点「停止」或 TCP 超时断连，API 层必须毫秒级回调引擎 Abort 请求并释放物理块，杜绝僵尸请求空跑完 `max_tokens=4096`；发送缓存在独立异步 Ring Buffer 解耦，绝不阻塞 GPU 主循环。
3. **前缀感知路由（Prefix-Aware Routing）**：传统 Round-Robin 会把多轮对话打散到不同副本，令 Prefix Cache 命中率归零！现代网关（**SGLang Router / llm-d / Dynamo**）采用**带负载上限一致性哈希（Bounded-Load Consistent Hashing）**或轻量前缀树路由：常规负载将同前缀黏着到同一副本（命中率 **70%~90%**），目标副本 KV 水位或队列超限（如 >85%）立刻**溢出转发**至空闲节点防热点雪崩。

---

## 四、高频面试深挖 Q&A

1. **Q：为什么抢占通常踢「LIFO 最新请求」而非「最老/最长请求」？**  
   **A**：老请求离 `<EOS>` 更近，踢掉会拉爆 E2E P99 且容易造成长请求反复被踢的「活锁」；最新请求已生成 token 最少，Recompute/Swap 沉没成本最低。
2. **Q：能否用小模型预测 `output_length` 做短作业优先（SJF）调度？**  
   **A**：可行（如 S3, OSDI'23），能显著降平均延迟；但工程必须加 **Aging 老化提权** 防止被误判为长请求的作业永久饿死，且显存仍靠 PagedAttention 按需兜底。
3. **Q：GPU 利用率仅 60% 却大面积 504 超时，怎么排查？**  
   **A**：依次查四点：（1）KV 使用率是否顶满 99% 且 `num_preemptions` 飙升；（2）队列是否被个别超长 Prefill 或未 Abort 的僵尸请求堵死；（3）CPU Python 调度/Tokenizer 单核跑满 100%；（4）网关负载均衡倾斜打爆单副本。
