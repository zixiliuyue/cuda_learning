# CUDA 进阶专题：原生 PagedAttention Decode 算子极致调优

> 基础实现见 [Day 94 README](./README.md) · 分页机制见 [Day 50 PagedAttention](../day50_paged_attention/README.md) · 数学推导见 [Day 31 FlashAttention](../day31_flash_attention/README.md) · 图协同见 [Day 92 CUDA Graph](../day92_cuda_graph/README.md)

Day 94 教学版 Kernel 给每个 `(seq_id, head_id)` 配 1 个 Warp 串行扫所有历史块；但在 **H100 + 32K 长上下文 + 小 Batch** 生产负载下，该映射的 HBM 带宽利用率不足 15%。本文深挖工业级 Decode 算子（vLLM V2 / FlashDecoding / FlashInfer）跑满 80%+ HBM 带宽的四大核心武器。

---

## 一、Decode Attention 瓶颈解剖：小 Batch 如何饿死 132 个 SM？

Decode 阶段每条序列仅有 **1 个 Query Token**（$Q \in \mathbb{R}^{1 \times d}$），却须读取全部历史 $L$ 个 $K, V \in \mathbb{R}^{L \times d}$：
- **极致 Memory-Bound**：FP16 下算术强度仅 $\approx 1.0\text{ FLOP/Byte}$（远低于 H100 拐点 ~295）；
- **SM 占有率塌方**：`Batch=2, H_q=32` 按 `(seq, head)` 发射仅产生 **64 个 CTA**，在 132 SM 的 H100 上**超半数 SM 彻底闲置**，并发显存请求数远不足以打满 3.35 TB/s HBM3 带宽。

---

## 二、FlashDecoding（Split-K 切序列 + 二阶段 LSE 归约）

**FlashDecoding / vLLM V2** 沿序列维度将历史 KV 切为 $S$ 段（如每段 512 Token），用多 CTA 并行扫同一请求的离散物理块，瞬间填满全部 SM：

```text
【Stage 1: Split-K 并行扫块】Grid = (num_splits, num_kv_heads, batch_size)
  CTA(s=0): 扫物理块 [0..31]  ──▶ 输出局部 O_0 + 标量 LSE_0 = m_0 + log(l_0)
  ...
  CTA(s=S-1): 扫尾部物理块    ──▶ 输出局部 O_{S-1} + 标量 LSE_{S-1}

【Stage 2: Combine 轻量化归约】Grid = (num_heads, batch_size)（仅数微秒）
  m_global = max_s(LSE_s),  w_s = exp(LSE_s - m_global)
  O_final  = (sum_s w_s * O_s) / (sum_s w_s)   ◀── 数学完全无损且数值防溢出！
```
当 `Batch * H_q` 够大或 `ctx_len <= 512` 时直接走单阶段 V1 省掉 Stage 2 开销；长序列小 Batch 动态切入 Split-K，HBM 利用率可从 25% 拉至 **80%+**。

---

## 三、vLLM 5D KV 物理排布与 128-bit 合并加载

朴素 `[num_blocks, block_size, num_kv_heads, head_size]` 在 Warp 协同点积时会产生跨步非合并读。vLLM 针对 K/V 采用非对称物理排布（向量宽度 $x = 16 / \text{sizeof}(T)$，FP16/BF16 时 $x=8$，对应 128-bit `uint4`/`float4`）：

| 缓存 | 工业级物理布局 | 硬件访存收益 |
| :--- | :--- | :--- |
| **K Cache** | `[num_blocks, num_kv_heads, head_size/x, block_size, x]` | Warp 内连续 `THREAD_GROUP` 一次发射 **`LDG.E.128`**，相邻线程组正好命中连续 `block_size` 槽位，100% 吃满 128B 缓存行 |
| **V Cache** | `[num_blocks, num_kv_heads, head_size, block_size]` | 线程固定持部分 `head_size` 维，沿最内层连续 `block_size` 向量读同维 V 值做加权累加，**零 SMEM 转置与 Bank Conflict** |

```cpp
// 1. 128-bit 向量合并加载 8 个 FP16 K 元素 (x=8)
using Vec128 = uint4;
const __half* k_ptr = k_cache + ((phys_blk * num_kv_heads + kv_head) * (HEAD_DIM / 8) + vec_idx)
                                * BLOCK_SIZE * 8 + token_in_blk * 8;
Vec128 k_vec = *reinterpret_cast<const Vec128*>(k_ptr); // 单条 LDG.E.128 合并事务
float qk = dot_8x_fp16_to_fp32(q_regs[vec_idx], k_vec); // Q 常驻寄存器

// 2. Stage 2 Combine：跨 Split 无损 LogSumExp 合并
float max_lse = -INFINITY;
for (int s = 0; s < num_splits; ++s) max_lse = fmaxf(max_lse, lse_ws[s]);
float denom = 0.0f, acc = 0.0f;
for (int s = 0; s < num_splits; ++s) {
    float w = expf(lse_ws[s] - max_lse);
    denom += w; acc += w * out_ws[s * HEAD_DIM + d];
}
final_out[d] = acc / denom;
```

---

## 四、GQA 组内共享 KV 与 FlashInfer JIT 特化

1. **GQA 共享 KV（GEMV → 小 GEMM）**：Llama-3 70B（`G = H_q/H_kv = 8`）若按 Query Head 独立读 KV 会重复搬运 8 遍。将同组 $G$ 个 Query 打包进同一 CTA，**HBM KV 读流量立降 $G\times$**；当 $G \ge 8$（如 DeepSeek MLA）更能直接启用 **Tensor Core `mma`** 加速。
2. **FlashInfer 架构跃迁**：
   - **C++ JIT 模板特化**：按实际 `(head_dim, group_size, page_size, fp8_kv, sliding_window)` 即时生成零分支紧凑内核，大幅压低寄存器占用；
   - **Persistent Plan + CUDA Graph**：Host 预计算变长 Split-K 调度表写入固定 GPU 缓冲，无缝衔接 Day 92 的静态图重放；
   - **Cascade Attention**：把共享 System Prompt 抽为公共 KV 树只读一次，再用 LSE 合并各请求私有后缀。

---

## 五、`ncu` 调优验收指标与高频面试追问

- **核心 `ncu` 指标**：`dram__throughput.avg.pct_of_peak_sustained_elapsed`（健康目标 **70%–85%**）、`sm__warps_active`（防 >128 regs 致 Occupancy 塌方）、`l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`（验证 128B 缓存行无浪费）。
- **问：KV Cache 量化为 FP8 在 Decode 能提速近 2×，为何 Prefill 提速很小？**
  **答**：Decode 是纯 HBM 带宽受限，FP8 直接把 KV 访存量砍半；Prefill 是 Compute-Bound，若仅压缩存储而反量化回 FP16 算 MMA，计算上限不变（除非同步切 FP8 Tensor Core）。
- **问：为何 Stage 1 只需存 1 个标量 `LSE_s = m_s + ln(l_s)`，而非同时存 `m_s` 与 `l_s`？**
  **答**：因 $l_s = e^{-m_s}\sum e^{x_i}$，故 $\text{LSE}_s = \ln(\sum e^{x_i})$。各段先输出归一化 $O_s$，合并时 $e^{\text{LSE}_s - m_{\text{global}}} O_s = e^{-m_{\text{global}}}\sum e^{x_i}V_i$ 数学严格等价、防溢出且省一半元数据读写。
