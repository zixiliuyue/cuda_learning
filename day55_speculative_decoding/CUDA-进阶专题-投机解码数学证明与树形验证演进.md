# CUDA 进阶专题：投机解码数学证明与树形验证演进

> 关联：[Day 55 README](./README.md) · Roofline 原理：[Day 48 Prefill/Decode 算术强度](../day48_transformer_decoder/CUDA-进阶专题-Prefill与Decode计算本质与算术强度对比.md) · 采样底层：[Day 52 GPU 采样优化](../day52_sampling/CUDA-进阶专题-大词表GPU采样瓶颈与拒绝采样优化.md)

---

## 一、Roofline 视角：为什么「并行验 $\gamma+1$ 个」几乎和「算 1 个」一样快？

低/中并发 Decode（$B \ll B^*$，H100 拐点 ~345）完全受限于读取大模型权重的 HBM 带宽。因此让目标模型（Target）一次前向并行验证 $\gamma+1$ 个 token，耗时与只算 1 个 token 几乎一致——投机解码正是利用空闲 Tensor Core 算力把串行 Decode 变成「迷你并行 Prefill」。

---

## 二、严格数学证明：拒绝采样为何 100% 保持目标分布 $p(x)$ 无损？

设某步目标分布为 $p(x)$，草稿分布为 $q(x)$（$\sum_{x\in\mathcal{V}} p(x)=\sum_{x\in\mathcal{V}} q(x)=1$）。

**采样规则**：先抽草稿 $x \sim q(x)$ 与 $r \sim U(0,1)$：
- 若 $r \le \min\!\big(1, \frac{p(x)}{q(x)}\big)$：**接受**，输出 $X=x$；
- 否则：**拒绝**，从修正残差分布 $p'(x) = \frac{\max(0,\; p(x)-q(x))}{\sum_{y}\max(0,\; p(y)-q(y))}$ 重采样输出 $X$。

### 证明：$P(X = x) \equiv p(x),\; \forall x \in \mathcal{V}$

1. **单步接受率与拒绝率**：候选 $y$ 被抽中且接受的概率为 $q(y)\min(1, p(y)/q(y)) = \min(p(y), q(y))$。总接受率 $\alpha = \sum_y \min(p(y), q(y))$，总拒绝率 $\beta = 1 - \alpha$。
2. **证明 $p'(x)$ 分母恰好等于 $\beta$**：由实数恒等式 $a = \min(a,b) + \max(0, a-b)$ 对词表求和：
   $$1 = \sum_y p(y) = \sum_y \min(p(y), q(y)) + \sum_y \max(0, p(y)-q(y)) \implies \sum_y \max(0, p(y)-q(y)) = 1 - \alpha = \beta$$
   （该量也等于全变差距离 $D_{\text{TV}}(p, q)$。）
3. **合并两条互斥路径的总概率**：
   $$
   \begin{aligned}
   P(X = x) &= P(\text{提议 } x \text{ 且接受}) + P(\text{拒绝}) \cdot p'(x) \\
   &= q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + \beta \cdot \frac{\max(0,\; p(x)-q(x))}{\beta} \\
   &= \min(p(x), q(x)) + \max(0,\; p(x)-q(x)) = p(x) \qquad \blacksquare
   \end{aligned}
   $$

对长度 $\gamma$ 的草稿链，在首个拒绝点重采样并截断（全接受则在 $\gamma+1$ 位采 Bonus Token），由数学归纳法即证整条自回归联合分布严格无损！

---

## 三、最优草稿长度 $\gamma^*$ 与大 Batch 失效拐点

设单步平均接受率为 $\alpha$，草稿与目标模型单步耗时比为 $c = T_{\text{draft}} / T_{\text{target}}$。每轮期望产出满足截断几何分布：

$$E[N] = \sum_{k=0}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha} \implies \text{Speedup}(\gamma, \alpha, c) = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}$$

| 接受率 $\alpha$ | 代价比 $c$ | $\gamma=2$ | $\gamma=4$ | $\gamma=6$ | $\gamma=8$ | 最优 $\gamma^*$ 与峰值加速 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.60** | 0.05 | 1.78× | **1.92×** | 1.85× | 1.75× | $\gamma^*=4$ (**1.92×**) |
| **0.80** | 0.05 | 2.22× | 2.80× | **3.04×** | 3.09× | $\gamma^*=7$ (**3.10×**) |
| **0.85** | 0.02 | 2.48× | 3.43× | 4.02× | **4.37×** | $\gamma^*=11$ (**4.52×**) |
| **0.80** | 0.20 | 1.74× | **1.87×** | 1.79× | 1.67× | $\gamma^*=3$ (**1.89×**) |

> **大 Batch 陷阱**：当并发 $B$ 增大导致 $B(\gamma+1) > B^*$（越过算力拐点），Target 验证时间随 $\gamma$ 线性暴涨；因 $E[N] < \gamma+1$，投机解码总吞吐反而低于普通 Decode！生产引擎在高并发时必须动态缩减 $\gamma$ 或自动关闭投机。

---

## 四、架构演进：独立小模型 → Medusa → EAGLE 与树形验证（Tree Attention）

| 代际 | 代表方案 | Draft 结构与代价比 $c$ | 核心突破 | 典型加速 |
| :--- | :--- | :--- | :--- | :---: |
| **1. 独立小模型** | 70B + 1B/8B | 独立小 Transformer ($c \approx 0.05\text{–}0.15$) | 免微调，但双模型并行与词表对齐繁琐 | 1.8× ~ 2.5× |
| **2. 多头并行** | **Medusa** | 顶层隐藏态外挂 $K$ 个独立 MLP 头 | 零独立模型；但各头独立预测忽略条件依赖 | 2.0× ~ 2.5× |
| **3. 特征级自回归** | **EAGLE / EAGLE-2/3** | 单层轻量 Decoder（输入 Target 特征 + token） | $c < 0.02$ 且保留条件依赖 + 动态上下文草稿树 | **3.0× ~ 5.0×** |
| **4. 零训练自投机** | **Prompt Lookup / N-gram** | 直接从输入 Prompt 匹配片段当草稿 | 零参数，摘要/代码编辑高拷贝场景白嫖加速 | 2× ~ 4× |

### Tree Attention Verification Mask：单次前向并行验证整棵候选树
为避免链式草稿「猜错一步全盘作废」，Medusa/EAGLE 将一棵多分支候选树拍平为 1D 序列，配合**非连续 `position_ids` + 祖先掩码**一次性送入 Target 验证：

```text
候选树:      t0(10)            拍平输入: [t0, a1, b1, a2, a3, b2]
            /      \           pos_ids : [10, 11, 11, 12, 12, 12]
         a1(11)    b1(11)
         /    \       \        Tree Attention Mask (仅看历史前缀 + 树上严格祖先):
      a2(12) a3(12)  b2(12)      t0 [1 0 0 0 0 0]   a2 [1 1 0 1 0 0] (仅看 t0→a1→a2)
                                 a1 [1 1 0 0 0 0]   a3 [1 1 0 0 1 0] (仅看 t0→a1→a3)
                                 b1 [1 0 1 0 0 0]   b2 [1 0 1 0 0 1] (仅看 t0→b1→b2)
```

验证后选出最长接受路径（如 `t0→a1→a3`）写入主 Paged KV Cache，落选分支直接丢弃。

---

## 五、高频面试深挖 Q&A

1. **Q：`T=0`（Greedy）下投机解码如何简化？为什么仍偶发分叉？**  
   **A**：简化为精确匹配 `draft == argmax(p_target)`；但验证是 $M=\gamma+1$ 的小 GEMM，普通 Decode 是 $M=1$ 的 GEMV，不同 Tile 浮点舍入偶发令接近平局的 Logits 翻转。
2. **Q：EAGLE-3 相比 EAGLE-1/2 为何接受率暴涨？**  
   **A**：EAGLE-1/2 预测顶层特征存在训练/推理特征暴露偏差；EAGLE-3 融合 Target 低/中/高三层特征并采用 Training-time Test 直接预测 Token，消除了自回归特征漂移。
3. **Q：树形验证与 PagedAttention 结合如何防 KV 碎片？**  
   **A**：切忌把 64 个候选树节点全写进主 KV Pool 再回滚；应在验证期使用临时 Scratchpad Buffer，选出唯一获胜路径后再一次性顺序写入 Paged KV 物理块。
