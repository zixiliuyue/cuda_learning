# CUDA 进阶专题：序列并行与长上下文 ContextParallel 辨析

> 导航：[本天实验](./README.md) · [Day 70 张量并行](../day70_tensor_parallel/CUDA-进阶专题-Megatron张量并行数学等价与通信消除.md) · [Day 74 3D/4D 混合并行](../day74_3d_parallel/CUDA-专题-3D与4D混合并行硬件拓扑映射法则.md)

---

## 一、核心辨析：Megatron SP ≠ Context Parallel (CP)

面试中极易将二者混为一谈，实际上它们是**完全正交的两个并行维度**：

| 维度 | Megatron SP（Sequence Parallel） | Context Parallel（CP：Ring / Ulysses） |
| :--- | :--- | :--- |
| **核心目标** | 消除纯 TP 下 **LN / Dropout / Residual** 的冗余激活 | 突破 **128K–1M 长上下文** 的 Attention $O(S^2)$ 算力与显存墙 |
| **与 TP 关系** | **绑定 TP**（共用 TP 进程组，`SP == TP`） | **完全独立正交**（可单独用，也可与 TP+SP 叠加） |
| **切分范围** | 仅切**非 TP 区**（LN/Dropout）；Attn/MLP 仍切特征维 | **全层沿 $S$ 切分**（Attn、MLP、LN 全部只看 $S/P$） |
| **通信原语** | `AllGather` + `ReduceScatter`（拆解原 TP AllReduce） | Ring：`P2P Send/Recv`；Ulysses：`All-to-All` |
| **额外通信量** | **严格为 0**（对比纯 TP 一字节不增！） | 新增跨 CP 通信（需长序列计算掩盖） |

---

## 二、Megatron SP 魔术：零额外通信砍掉冗余激活

纯 TP 下，LayerNorm / Dropout / Residual 激活在所有 TP rank 全量复制（占单层总激活 ~30%–40%）。Megatron v3 利用 **Ring AllReduce $\equiv$ ReduceScatter + AllGather** 的恒等式，直接把 AllReduce 撕开两半夹住 LN/Dropout：

```text
[纯 TP]  X(s,h) ─▶ LN ─▶ ColLinear ─▶ RowLinear ─▶ [AllReduce] ─▶ Dropout ─▶ X(s,h)
                                                        │ 拆开两半！
[TP+SP]  X(s/T,h) ─▶ LN ─▶ [AllGather] ─▶ Col ─▶ Row ─▶ [ReduceScatter] ─▶ Dropout ─▶ X(s/T,h)
```

- **通信守恒证明**：$V_{\text{AG}} + V_{\text{RS}} = \frac{T-1}{T}bsh + \frac{T-1}{T}bsh = 2\frac{T-1}{T}bsh \equiv V_{\text{AllReduce}}$。
- **反向共轭**：`ReduceScatter` 反向是 `AllGather`，`AllGather` 反向是 `ReduceScatter`。
- **免费红利**：LN/Dropout 激活与计算全降至 $1/T$，总通信字节数为零增量！唯一额外工作是步末对极小的 LN 参数（$2h$）梯度在 TP 组内做一次 AllReduce。

---

## 三、Context Parallel（CP）双雄：Ring Attention vs DeepSpeed Ulysses

设 CP 并行度为 $P$，序列长度 $S$ 达 128K–1M：

### 3.1 Ring Attention 与 ZigZag 因果负载均衡

各卡持有本地 $Q_r$，沿逻辑环异步传递 $(K, V)$ 块 $P-1$ 步，配合 FlashAttention Online Softmax 增量融合。
- **通信完全隐藏条件**（单步算 $4 b (S/P)^2 h$ FLOPs，传 $4 b (S/P) h_{kv}$ Bytes BF16）：
  $$\frac{S}{P} \ge \frac{h_{kv}}{h} \cdot \frac{\text{TFLOPS}_{\text{eff}}}{\text{BW}_{\text{link}}}$$
  得益于 GQA（$h_{kv}/h = 1/8$），单卡序列长仅需数 K 即可跨 IB 100% 重叠隐藏。
- **因果掩码负载失衡与 ZigZag 破局**：连续切分时 Rank 0 只算 $1/P^2$ 三角形而 Rank $P-1$ 算满梯形（计算差 $2P-1$ 倍！）。**ZigZag Ring** 将序列切为 $2P$ 块并首尾配对分配：

```text
P=4，切 8 块 [0..7]：
  Rank 0: (块 0, 块 7)  |  Rank 1: (块 1, 块 6)  |  Rank 2: (块 2, 块 5)  |  Rank 3: (块 3, 块 4)
  每卡有效因果注意力面积严格相等 → 计算量与显存 100% 均衡！
```

### 3.2 DeepSpeed Ulysses（All-to-All 头-序转置）

```text
[b, S/P, n_h, d] ──AllToAll──▶ [b, S, n_h/P, d] (本地标准 FlashAttn，零掩码失衡!) ──AllToAll──▶ [b, S/P, n_h, d]
```

- **通信优势**：单卡前向发送量 $\frac{P-1}{P}\cdot\frac{2 b S (h+h_{kv})}{P}$（随 $P$ 增大反而下降！），且天然兼容任意自定义 Mask / FlashAttn-3；
- **致命天花板**：必须满足 **$P \le n_{kv}$**（GQA 如 $n_{kv}=8$ 锁死 Ulysses 上限为 8，无法扩至 32/64）。

### 3.3 工业终极形态：USP（Unified Sequence Parallelism）

2D 组合 $P = P_{\text{Ulysses}} \times P_{\text{Ring}}$：**机内 NVLink 放 Ulysses**（$\le n_{kv}$，吃满全双工带宽且零步数延迟），**跨机 IB 放 ZigZag Ring**（突破 $n_{kv}$ 限制且只传极小 GQA KV 块）。

```python
# ZigZag Ring Attention 核心块切分与因果掩码路由伪代码
chunks = torch.chunk(x, 2 * cp_size, dim=1)          # 序列均分 2P 块
local_x = torch.cat([chunks[cp_rank], chunks[2 * cp_size - 1 - cp_rank]], dim=1)
# Ring 循环第 step 步收到远端 (k_blk, v_blk) 后：
# - 若 k_blk 位于 local_q 之前 → flash_attn(causal=False)
# - 若 k_blk 与 local_q 同块  → flash_attn(causal=True)
# - 若 k_blk 位于 local_q 之后 → 直接 skip（零计算！）
```

---

## 四、高频面试追问（Interview Follow-ups）

1. **Q：开启 CP 后，MLP 和 LayerNorm 需要通信吗？**  
   A：完全不需要！它们是 Token-wise 算子，每卡独立算自己的 $S/P$ 个 token，仅 Attention（与全局 Loss 归约）需要跨 CP 通信。
2. **Q：ZigZag 切分把连续序列拆散了，RoPE 和 Causal Mask 怎么处理？**  
   A：RoPE 按每个块的**全局原始位置索引**生成 $\cos/\sin$；Ring 迭代遇到 $(Q_{\text{blk}}, K_{\text{blk}})$ 时按全局位置分 3 类：① $K$ 全在 $Q$ 前→无 Mask 全算；② $K$ 全在 $Q$ 后→直接跳过；③ 同块→Causal FlashAttn。
3. **Q：短序列（如 4K）为何不用 CP 替代 DP？**  
   A：$S/P$ 过短会跌破计算-通信重叠阈值，且 FlashAttn 块太短导致 SM 占用率暴跌；DP 切 Batch 不破坏单序列密度且通信仅在步末触发，效率远高于 CP。
