# CUDA 进阶专题：KV Cache 显存精算与 MHA 到 MLA 压缩演进

> 关联：[Day 49 README](./README.md) · 上一篇：[Day 48 Prefill/Decode 算术强度](../day48_transformer_decoder/CUDA-进阶专题-Prefill与Decode计算本质与算术强度对比.md) · 下一篇：[Day 50 PagedAttention 全景](../day50_paged_attention/CUDA-专题-LLM推理显存管理全景与PagedAttention.md)

---

## 一、KV Cache 精确公式与 7B / 70B 实战核算

标准 Decoder 的精确 KV Cache 显存占用为：

$$\text{VRAM}_{\text{KV}} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot S \cdot B \cdot \text{bytes}$$

- $2$：Key + Value；$L$：层数；$n_{kv}$：**KV 头数**（注意 GQA/MQA 用 `num_key_value_heads`，绝非 `num_attention_heads`）；$d_h$：单头维度（常为 128）；$S$：序列总长；$B$：并发数；$\text{bytes}$：FP16=2、FP8/INT8=1。

### 主流 7B/8B、70B 与 DeepSeek-V3 精算对照（FP16, bytes=2）

| 模型 | 架构 | $L$ | $n_q / n_{kv}$ | 单 Token KV | $S=8\text{K}, B=1$ | $S=8\text{K}, B=32$ | FP16 权重 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-2-7B** | MHA | 32 | 32 / 32 | **512 KB** | 4.0 GB | **128.0 GB** | ~13.5 GB |
| **Llama-3-8B** | GQA-4× | 32 | 32 / 8 | **128 KB** | 1.0 GB | **32.0 GB** | ~16.1 GB |
| **Qwen2.5-7B** | GQA-7× | 28 | 28 / 4 | **56 KB** | 0.44 GB | **14.0 GB** | ~15.2 GB |
| **Llama-3-70B** | GQA-8× | 80 | 64 / 8 | **320 KB** | 2.5 GB | **80.0 GB** | ~141 GB |
| **DeepSeek-V3 (671B)** | **MLA** | 61 | 128 / 潜向量 576 | **68.6 KB** | **0.54 GB** | **17.2 GB** | ~671 GB (FP8) |

> **关键结论**：671B 参数的 DeepSeek-V3 单 Token KV 仅为 8B Llama-3 的约一半！而在单张 80GB H100 上部署 Llama-3-8B（可用 KV 显存约 60 GB），$S=8\text{K}$ 时最大并发 $B_{\max} = \lfloor 60\text{ GB} / 1.0\text{ GB}\rfloor = 60$；开启 FP8 KV Cache 后并发直接翻倍至 **120**。

---

## 二、架构压缩演进：MHA → MQA → GQA → DeepSeek MLA

```text
MHA (n_kv=n_q)        MQA (n_kv=1)          GQA (n_kv=n_q/g)
Q0 Q1 Q2 Q3           Q0 Q1 Q2 Q3           Q0 Q1   Q2 Q3
 │  │  │  │            └─┴──┬──┴─┘           └┬┘     └┬┘
K0 K1 K2 K3                 K0                K0      K1    (兼顾精度与 4~8× 压缩)

MLA (DeepSeek-V2/V3/R1)：低秩联合压缩 + 解耦 RoPE
h_t ──► W^DKV ──► c_t^KV (d_c=512)   ◄── KV Cache 仅存低秩潜向量 c_t^KV
    ──► W^KR  ──► k_t^R  (d_R=64)    ◄── + 所有头共享的旋转位置键 k_t^R
                  (每层仅 576 维，比 128 头 MHA 的 32768 维暴压 98.2% / 57×！)
```

| 架构 | KV 压缩比 | Decode Attention 算术强度 (FP16) | 精度/特点 |
| :--- | :---: | :---: | :--- |
| **MHA** | $1\times$ | 1 FLOP/Byte | 基准表达力，长文显存爆炸 |
| **MQA** | $n_q\times$ | $n_q$ FLOPs/Byte | 极限压缩，但训练/长文易掉点 |
| **GQA** | $g = n_q/n_{kv}\times$ | $g$ FLOPs/Byte | 几乎无损，中小模型绝对主流 |
| **MLA** | $\frac{2n_h d_h}{d_c+d_R} \approx 57\times$ | 极高（全部头共享单份 $c^{KV}$） | **超越 MHA**，推理期靠权重吸收零还原 |

---

## 三、DeepSeek MLA 核心揭秘：解耦 RoPE 与权重吸收（Weight Absorption）

### 1. 联合低秩压缩与 RoPE 冲突
MLA 先把隐藏态 $h_t$ 压进窄潜向量 $c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}$，理论上第 $i$ 头的键值为 $k_{t,i}^C = W_i^{UK} c_t^{KV}$、$v_{t,i}^C = W_i^{UV} c_t^{KV}$。
- **RoPE 陷阱**：若直接对 $k_{t,i}^C$ 加旋转编码 $R_t$，则点积出现 $(q_{t,i})^T R_{j-t} W_i^{UK} c_j^{KV}$——相对位置矩阵 $R_{j-t}$ 卡在中间，无法合并权重，被迫为每个历史 token 还原完整 $K$，带宽炸裂；
- **解耦 RoPE（Decoupled RoPE）**：把 Q、K 拆为「无 RoPE 的内容支路 $C$」与「加 RoPE 的位置支路 $R$」拼接：$q_{t,i} = [q_{t,i}^C; q_{t,i}^R]$，$k_{j,i} = [k_{j,i}^C; k_j^R]$（其中 $k_j^R = \text{RoPE}(W^{KR} h_j) \in \mathbb{R}^{d_R}$ 全头共享）。

### 2. Decode 阶段矩阵吸收（免还原完整 K/V）
利用矩阵结合律，直接在低秩空间完成 Attention：
1. **吸收 $W_i^{UK}$ 进 Query**：$\tilde{q}_{t,i}^C = (W_i^{UK})^T q_{t,i}^C \in \mathbb{R}^{d_c}$，分数直接算 $\text{Score}_{t,j,i} = (\tilde{q}_{t,i}^C)^T c_j^{KV} + (q_{t,i}^R)^T k_j^R$；
2. **吸收 $W_i^{UV}$ 进 $W_i^O$**：先用注意力权重 $A_{t,j,i}$ 直接对 $c_j^{KV}$ 加权求和，最后统一升维输出：
   $$o_t = \sum_{i=1}^{n_h} (W_i^O W_i^{UV}) \left(\sum_{j \le t} A_{t,j,i} c_j^{KV}\right)$$

```python
# MLA Decode 吸收模式核心计算（KV Cache 仅存 c_kv:[B,S,d_c] 与 k_rope:[B,S,d_r]）
q_abs = torch.einsum("bhd,hdc->bhc", q_c, W_UK)              # W_UK 吸收到单 token Query
scores = (torch.einsum("bhc,bsc->bhs", q_abs, c_kv)          # 直接与压缩潜向量点积
        + torch.einsum("bhr,bsr->bhs", q_r, k_rope))
attn = torch.softmax(scores * scale, dim=-1)
u = torch.einsum("bhs,bsc->bhc", attn, c_kv)                 # 直接聚合 c_kv，绝不还原 V
out = W_O(torch.einsum("bhc,hcd->bhd", u, W_UV).reshape(B, -1))
```

> **工程双路径**：Prefill 阶段不吸收（展开成标准 $d_h=128$ 的 MHA，避免 $O(S^2 d_c)$ 4× 计算膨胀）；Decode 阶段切换为吸收模式（省带宽、零还原），FlashMLA 在 H100 上借此可把 Decode Attention 拉升到 >500 TFLOPS。

---

## 四、高频面试深挖 Q&A

1. **Q：为什么 MLA 吸收后反而把 Decode Attention 变成了高算术强度算子？**  
   **A**：全部 128 个注意力头共享读取同一份 $c_j^{KV}$（512 维）+ $k_j^R$（64 维），等效于 $g=128$ 的超级 MQA，FP16 算术强度飙升至 ~128 FLOPs/Byte（FP8 ~256），首次让 Decode Attention 逼近 Tensor Core 算力饱和区。
2. **Q：Tensor Parallelism 切分 GQA 模型时，如果 `TP > n_kv`（如 TP=8 但 `n_kv=4`）怎么办？**  
   **A**：无法继续切分 KV 头，只能把每份 KV 头在多卡间**复制**（每 2 卡共享同 1 份 KV 副本），导致总 KV 显存不再随 TP 线性下降。
3. **Q：滑窗注意力（SWA）与 MLA/GQA 的关系是什么？**  
   **A**：纯滑窗会截断远距检索（大海捞针崩溃），现代长文模型常采用「局部 SWA + 周期性全局 GQA/MLA 层」混合，再叠加 FP8 KV 量化与 PagedAttention 压榨极限并发。
