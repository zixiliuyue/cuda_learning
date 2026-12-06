# CUDA 进阶专题：大词表 GPU 采样瓶颈与拒绝采样优化

> 关联：[Day 52 README](./README.md) · 上游融合：[Day 54 算子融合](../day54_fused_inference/CUDA-专题3-算子融合（Kernel%20Fusion）实战案例.md) · 引擎工程：[Day 58 工程红线与 Benchmark](../day58_mini_llm_engine/CUDA-进阶专题-推理引擎工程红线与端到端Benchmark口径.md)

---

## 一、128K~256K 大词表如何让朴素采样变成 Decode 瓶颈？

现代多语言大模型词表已暴涨至 **128,256（Llama-3）、152,064（Qwen2.5）、256,000（Gemma-2/3）**。当 $B=64, V=152,064$ 时，单步 FP32 Logits 体积达 **$38.9\text{ MB}$**。

```text
❌ 朴素 Top-P 流水线（6~8 趟全词表 HBM 读写 + 全局排序）：
  Logits(39MB) ─► /T ─► Softmax(3趟归约) ─► torch.sort(RadixSort 多趟扫 39MB!)
               ─► cumsum ─► mask & renorm ─► multinomial
  总 HBM 流量 500~800 MB/步！RTX 5060 Ti 耗时 1.5~3.0 ms；
  即便在 H100 上，对 8B 量化模型（整网前向 ~5ms）也能吃掉 15%~25% 的 TPOT！
```

大词表概率分布极度尖锐（前 5~50 个 token 常占 99%+ 质量），对 25 万个近零长尾做全量 $O(V \log V)$ 排序是巨大浪费。

---

## 二、绕过全词表排序的三大 GPU 采样优化

### 1. 纯随机采样：Gumbel-Max Trick 消除 Softmax
对独立均匀随机数 $u_i \sim U(0, 1)$，由 Gumbel-Max 定理：
$$x^* = \arg\max_{i \in [1, V]} \left(\frac{\ell_i}{T} - \ln(-\ln u_i)\right) \sim \text{Softmax}(\ell / T)$$
片上用 Philox RNG 现场生成 $u_i$ 并直接做 Block 级 `argmax` 归约——**彻底免除 `exp`、求和归一化与 `multinomial`**，HBM 仅读 1 遍 Logits，零中间写回。

### 2. FlashInfer 双枢轴拒绝采样（Dual-Pivot Rejection Sampling）
针对最慢的 **Top-P / Top-K 联合采样**，FlashInfer 彻底抛弃排序，直接迭代判定随机抽中的候选是否落在 Top-P 核内：

```text
初始化概率下界 pivot = 0：
  Loop:
    1. 单趟扫描有效子集 {i : p_i >= pivot}，用 Gumbel/均匀采样抽取候选 token c（概率 p_c）
    2. 同趟顺带累加 sum_greater = Σ_{p_i > p_c} p_i（以及 count_greater 用于 Top-K）
    3. 判定：若 sum_greater < top_p 且 count_greater < top_k ──► ACCEPT，立刻返回 c！
             否则 c 落在长尾 ──► REJECT，抬高下界 pivot = p_c（剪掉海量长尾），继续下一轮！
```

- **收敛极快**：每轮拒绝均按概率质量对数级砍掉搜索空间，真实 LLM 分布下平均仅 **1.1 ~ 1.8 轮**收敛；
- **单 Kernel 零缓冲**：全程在寄存器与 SMEM 完成，不分配 `[B, V]` 排序缓冲，128K~256K 词表上比 `torch.sort` 快 **5× ~ 15×**（耗时压至 **50~150 $\mu$s**）。

### 3. 异构批参数融合
把同批不同用户的 `temperatures[B]`、`top_p[B]`、`top_k[B]` 打包传给单个融合采样 Kernel（每 Block 处理 1 条请求，内部走 Greedy 或 Rejection 分支），严禁按参数拆批多次 Launch。

---

## 三、`temperature=0` 确定性与 GPU 原地重复惩罚

### 1. 为何 `T=0`（Greedy）线上依然偶发输出分叉？
根源不在采样器，而在上游 **GEMM 浮点非结合律** $(a+b)+c \ne a+(b+c)$：请求单独跑（$B=1$）与混批跑（$B=37$）时，cuBLAS 选择的 Tile/Split-K 路径不同，导致 BF16 Logits 出现 $10^{-2} \sim 10^{-3}$ 扰动；若前两名候选分差小于该扰动，`argmax` 翻转并经自回归放大。工程上 `T=0` 必须走独立 `argmax` 快路径（严禁 `/0` 产生 `NaN`），强审计场景才开确定性 cuBLAS（牺牲 10%~20% 算力）。

### 2. Repetition / Frequency / Presence Penalty 的零同步 GPU Kernel
HuggingFace **Repetition Penalty**（$\theta > 1$）有经典符号坑——**正 Logit 除以 $\theta$，负 Logit 必须乘以 $\theta$**（否则把负值变大反而鼓励重复！）：
$$\ell'_v = \begin{cases} \ell_v / \theta & (\ell_v > 0) \\ \ell_v \cdot \theta & (\ell_v \le 0) \end{cases}, \qquad \ell''_v = \ell'_v - \alpha_{\text{freq}}\cdot c_v - \alpha_{\text{pres}}\cdot \mathbb{I}[c_v > 0]$$

用 CSR 压缩历史 token 计数原地修改，避免 CPU 循环拼索引与全词表扫描（复杂度 $O(S)$ 而非 $O(V)$）：
```cpp
__global__ void apply_penalties_csr(float* __restrict__ logits,
    const int32_t* tok_ids, const int32_t* counts, const int32_t* row_ptr,
    const float* rp, const float* fp, const float* pp, int V) {
    int b = blockIdx.x;
    for (int i = row_ptr[b] + threadIdx.x; i < row_ptr[b + 1]; i += blockDim.x) {
        int v = tok_ids[i], c = counts[i];
        float l = logits[b * V + v];
        if (rp[b] != 1.0f) l = (l > 0.0f) ? (l / rp[b]) : (l * rp[b]);
        logits[b * V + v] = l - fp[b] * c - (c > 0 ? pp[b] : 0.0f);
    }
}
```

---

## 四、高频面试深挖 Q&A

1. **Q：为什么采样前要把 BF16 Logits 升精到 FP32？**  
   **A**：BF16 仅 7 位尾数，15 万词表 `exp` 累加极易大数吃小数并令 `top_p` 截断阶梯化；最佳实践是在融合采样 Kernel 读取时片上升精 FP32，避免落地 39MB FP32 中间张量。
2. **Q：TP=8 切分 152K 词表的 LM Head 时，采样如何省通信？**  
   **A**：传统 AllGather 拼回 152K 完整 Logits 通信量大且每卡重复算；分布式采样可先在各卡本地 19K 分片求局部 max/sum_exp 或局部 Top-K，再仅 AllGather 极小候选集。
3. **Q：`top_k`、`top_p`、`min_p` 同时开启时顺序为何敏感？**  
   **A**：标准顺序：`Penalties → /T → Top-K / Min-P / Top-P → 采样`。`min_p`（剔除 $< p_{\max}\cdot\text{min\_p}$）无需排序、单趟可融合，高温度下比纯 Top-P 更稳健。
