# CUDA 进阶专题：流水线并行气泡率推导与调度演进

> 导航：[本天实验](./README.md) · [Day 70 张量并行](../day70_tensor_parallel/CUDA-进阶专题-Megatron张量并行数学等价与通信消除.md) · [Day 74 3D/4D 混合并行](../day74_3d_parallel/CUDA-专题-3D与4D混合并行硬件拓扑映射法则.md)

---

## 一、四大流水线调度气泡率严格推导

设流水线共有 $p$ 个 Stage，每个 Global Batch 拆分为 $m$ 个 Micro-batch，单 Stage 前向耗时 $t_F$、反向耗时 $t_B$（$t_B \approx 2 t_F$）。定义气泡率 $\text{Bubble} = \frac{T_{\text{total}} - T_{\text{useful}}}{T_{\text{total}}}$。

### 1.1 GPipe（F-then-B）
全部 $m$ 个微批先跑完前向再统一反向：有效计算 $m(t_F+t_B)$，首尾填充与排空浪费 $(p-1)(t_F+t_B)$：
$$B_{\text{GPipe}} = \frac{p - 1}{m + p - 1}$$
**致命短板**：Stage 0 必须同时缓存全部 **$m$ 份**微批激活（显存 $O(m)$），增大 $m$ 降气泡会直接 OOM。

### 1.2 1F1B（PipeDream-Flush / Megatron v1）
拆为 **Warmup（Stage $r$ 先做 $p-r$ 次前向）→ Steady（严格 1F1B 交替）→ Cooldown**：

```text
p=4, m=6 的 1F1B 稳态排布（F=前向, B=反向, .=气泡）
Stage 0: F0 F1 F2 F3 | B0 F4 B1 F5 | B2 .. B3 .. B4 .. B5   (峰值在途激活 = 4 = p)
Stage 1: .. F0 F1 F2 | B0 F3 B1 F4 | B2 F5 B3 .. B4 .. B5   (峰值在途激活 = 3)
Stage 2: .. .. F0 F1 | B0 F2 B1 F3 | B2 F4 B3 F5 B4 .. B5   (峰值在途激活 = 2)
Stage 3: .. .. .. F0 | B0 F1 B1 F2 | B2 F3 B3 F4 B4 F5 B5   (峰值在途激活 = 1)
```

- **气泡率不变**：仍为 $\frac{p-1}{m+p-1}$；
- **核心收益**：Stage 0 峰值激活从 $m$ 降至 **$p$**，与 $m$ 彻底解耦，使工程取 $m \ge 4p$（气泡 $<20\%$）成为现实。

### 1.3 Interleaved 1F1B（Megatron v2 虚拟阶段）
每张 GPU 承担 $v$ 个**不连续的虚拟 Stage**（Chunk），每个块耗时缩为 $1/v$，气泡窗口同比缩小 $1/v$：
$$B_{\text{Interleaved}} = \frac{p - 1}{v \cdot m + p - 1} \approx \frac{1}{v} B_{\text{1F1B}}$$
**代价**：① Stage 间 P2P 通信量放大 **$v$ 倍**；② Stage 0 峰值激活微增系数 $1 + \frac{p-1}{pm}$；③ 要求 $m$ 是 $p$ 的整数倍。

### 1.4 ZeroBubble（ZB-H1 / ZB-H2 / ZB-V，Qi et al. 2024）
将线性层反向 $B$ 拆解为两个依赖完全不同的 GEMM：
- **输入梯度 $B$**（$\nabla_X = \nabla_Y W^\top$）：在关键路径上，必须尽快算完回传上游；
- **权重梯度 $W$**（$\nabla_W = X^\top \nabla_Y$）：零跨卡依赖，可任意延迟并精准**填入 Cooldown / Warmup 气泡空隙**！

```text
传统 1F1B 末尾:  [ B2 ] [ 空闲气泡 ] [ B3 ] [ 空闲气泡 ]
ZeroBubble 末尾: [ B2 ] [  W0 填坑 ] [ B3 ] [  W1 填坑 ]  → 当 t_F ≈ t_B ≈ t_W 时气泡逼近 0！
```

为消除步末梯度裁剪范数（Grad Norm）和 Inf/NaN 全局同步重新引入的气泡，ZeroBubble 采用 **Post-Validation 乐观更新 + 异常回滚** 机制。DeepSeek-V3 的 **DualPipe** 更进一步结合双向流水与 B/W 拆分，顺带将 MoE All-to-All 完美隐藏在反方向计算中。

| 调度策略 | 气泡率公式 | Stage 0 峰值激活 | P2P 通信量 | 典型适用 |
| :--- | :---: | :---: | :---: | :--- |
| **GPipe** | $(p-1)/(m+p-1)$ | $O(m)$ | $1\times$ | 教学基线 |
| **1F1B** | $(p-1)/(m+p-1)$ | $O(p)$ | $1\times$ | 通用稳健基准 |
| **Interleaved 1F1B** | $(p-1)/(vm+p-1)$ | $O(p(1+\frac{p-1}{pm}))$ | $v\times$ | 千卡级标配（$v=2\sim 4$） |
| **ZeroBubble (H2/V)** | $\to 0$ | $O(p)$ | $1\times\sim 2\times$ | 极致吞吐 / 配合 DualPipe |

---

## 二、首尾 Stage 失衡问题与工程治理

现代 LLM 词表高达 $V = 128\text{k}\sim 256\text{k}$，导致各 Stage 耗时严重失衡：
- **Stage 0**：额外承载 Embedding 查表与位置编码，且 1F1B 峰值激活最多（$p$ 份）；
- **Stage $p-1$**：承载巨型 **LM Head（$h \to V$ GEMM）+ CrossEntropy Loss**，显存与算力堪比 1~2 个完整 Transformer Layer，成为拖垮全流水线的木桶短板！

**三大治理手段**：
1. **非对称层数切分**：首 Stage 少放 1 层、尾 Stage 少放 1~2 层（Megatron `--decoder-first/last-pipeline-num-layers`）；
2. **独立 Embedding / Loss 虚拟权重占位**：切分时显式将 Embedding/LM Head 计作等价层数（`--account-for-embedding/loss-in-pipeline-split`）；
3. **差异化激活重计算**：前几个 Stage（在途激活 $p$ 份）开重计算，后几个 Stage（激活仅 1~2 份）关闭重计算，同时均衡显存与耗时。

```python
# Megatron-Core 典型非对称 1F1B / Interleaved 切分示例（80 层 70B，PP=4，v=2）
# Stage 0 (含 Embedding) 与 Stage 3 (含 LM Head+Loss) 各少 1 层，中段多 1 层：
pipeline_model_parallel_size = 4
virtual_pipeline_model_parallel_size = 2
decoder_first_pipeline_num_layers = 19   # 原本 20 层，减 1 层平衡 Embedding + 峰值激活
decoder_last_pipeline_num_layers = 19    # 原本 20 层，减 1 层平衡 128k 词表 LM Head
```

---

## 三、高频面试追问（Interview Follow-ups）

1. **Q：Tied Embeddings（输入词表与 LM Head 共享权重）在 PP 下怎么同步梯度？**  
   A：Megatron 专门建立只含 `{Stage 0, Stage p-1}` 的 2 卡 `embedding_group`，每步反向结束后、Optimizer Step 前对其梯度做一次 `AllReduce(SUM)`。
2. **Q：PP 相邻 Stage 的 `send/recv` 为何容易死锁？如何规避？**  
   A：若所有 rank 同时阻塞式先 `send` 再 `recv`，消息大于底层缓冲阈值时会环形死锁。解法：① 奇偶错峰（偶 rank 先发后收，奇 rank 先收后发）；② 统一用 `dist.batch_isend_irecv`（底层 `ncclGroupStart/End` 原子提交）。
3. **Q：为什么说增大 PP 并不能降低 Stage 0 的峰值激活显存？**  
   A：Stage 0 单卡层数为 $L/p$，但 1F1B 峰值在途微批数为 $p$，两者相乘 $(L/p)\times p = L$ 恰好抵消！砍激活显存必须靠 SP、CP、微批 $b=1$ 或激活重计算。
