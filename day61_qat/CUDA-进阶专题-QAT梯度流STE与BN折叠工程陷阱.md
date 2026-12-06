# CUDA 进阶专题：QAT 梯度流 STE 与 BN 折叠工程陷阱

> 本文为 [Day 61 QAT 量化感知训练](./README.md) 的反向传播数学与工业落地深挖专题，跳过 STE 基础概念，直击 **STE 梯度近似偏差与权重震荡**、**LSQ 可学习步长梯度推导**、**BatchNorm 折叠在 QAT 训练期的抖动陷阱**以及**为何 QAT 学习率必须缩小 10 倍**。关联阅读：[Day 60 PTQ 校准](../day60_ptq_calibration/README.md)｜[Day 62 大模型量化](../day62_llm_quant/README.md)。

---

## 1. STE 梯度近似偏差与「权重震荡」现象

QAT 通过伪量化算子 $\hat{x} = s \cdot \text{clip}(\lfloor x / s \rceil, Q_N, Q_P)$ 注入离散误差，反向用 STE 近似：

$$\frac{\partial \hat{x}}{\partial x} \approx \mathbb{I}(Q_N \le x / s \le Q_P)$$

### 1.1 STE 为什么是有偏估计？

真实映射 $x \mapsto \hat{x}$ 在台阶内部导数为 0、在半整数跳变点 $(k + 0.5)s$ 处导数为狄拉克冲激 $\delta(\cdot)$。STE 将所有冲激「抹平」为常数 1，导致：
1. **梯度错位（Gradient Mismatch）**：前向计算 Loss 用的是离散值 $\hat{w}$，反向却把 $\frac{\partial \mathcal{L}}{\partial \hat{w}}$ 原样加到连续潜权重 $w$ 上。只要 $w$ 尚未跨过 $(k+0.5)s$，更新后的 $\hat{w}$ 纹丝不动，梯度持续沿同一方向推。
2. **权重震荡（Weight Oscillation）**：当最优连续点 $w^*$ 恰好落在两个量化台阶中点附近时，潜权重 $w$ 会在跳变边界两侧高频来回翻转（如在 $k$ 与 $k+1$ 间反复跳动），导致 Loss 抖动、无法收敛。

```
潜权重 w 在跳变点 (k+0.5)s 附近震荡：
  步 t  : w < (k+0.5)s ──► 量化为 k   ──► 梯度把 w 往右推 ──► 越过边界
  步 t+1: w > (k+0.5)s ──► 量化为 k+1 ──► 梯度把 w 往左推 ──► 退回边界
  后果  : 尤其在 INT2/INT4 下，大幅度学习率 + 震荡权重会使 BN 统计与相邻层剧烈失稳！
```

工程缓解策略：**余弦退火收尾 + 冻结震荡权重（DiffQ / Oscillation Dampening）**，在 QAT 末期逐步衰减学习率并引入正则项将边界权重吸附至就近整数格点。

---

## 2. LSQ（Learned Step Size Quantization）的尺度梯度推导

传统 QAT 用 EMA 或 MinMax 启发式更新步长 $s$，无法端到端针对任务 Loss 优化。**LSQ（Esser et al., ICLR 2020）** 将步长 $s$ 设为可学习参数，对 $\hat{x} = s \cdot \text{clip}(\lfloor x / s \rceil, -Q_N, Q_P)$ 求关于 $s$ 的偏导（对 $\lfloor \cdot \rceil$ 同样应用 STE）：

$$\frac{\partial \hat{x}}{\partial s} = \begin{cases} -Q_N, & x/s \le -Q_N \quad \text{（负饱和区）} \\ \lfloor x/s \rceil - x/s, & -Q_N < x/s < Q_P \quad \text{（内部区：恰为舍入残差！）} \\ Q_P, & x/s \ge Q_P \quad \text{（正饱和区）} \end{cases}$$

### 2.1 至关重要的梯度缩放因子 $g$

直接用上述公式更新 $s$ 极易发散！因为一个 per-tensor 的 $s$ 会接收整层 $N$ 个元素的梯度之和，而权重每个元素仅接收 1 份梯度，两者更新步幅量级相差 $\sqrt{N \cdot Q_P}$ 倍。LSQ 推导出必须对 $s$ 的梯度乘以归一化缩放因子：

$$g = \frac{1}{\sqrt{N \cdot Q_P}}$$

使得 $\frac{\|\Delta s\|}{s}$ 与权重相对更新量 $\frac{\|\Delta w\|}{\|w\|}$ 保持同一数量级：

```python
class LSQQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, qn, qp):
        x_div_s = x / s
        x_clip = torch.clamp(x_div_s, qn, qp)
        x_round = torch.round(x_clip)
        ctx.save_for_backward(x_div_s, x_round)
        ctx.qn, ctx.qp = qn, qp
        return x_round * s

    @staticmethod
    def backward(ctx, grad_out):
        x_div_s, x_round = ctx.saved_tensors
        qn, qp = ctx.qn, ctx.qp
        in_range = (x_div_s >= qn) & (x_div_s <= qp)
        # 1. 对输入 x 的梯度（带饱和截断的 STE）
        grad_x = grad_out * in_range.to(grad_out.dtype)
        # 2. 对步长 s 的梯度（三段式 + 1/sqrt(N*Qp) 平衡缩放）
        grad_s_elem = torch.where(
            x_div_s <= qn, torch.tensor(float(qn), device=x_div_s.device),
            torch.where(x_div_s >= qp, torch.tensor(float(qp), device=x_div_s.device),
                        x_round - x_div_s)
        )
        g = 1.0 / math.sqrt(x_div_s.numel() * qp)
        grad_s = (grad_out * grad_s_elem).sum() * g
        return grad_x, grad_s, None, None
```

---

## 3. BatchNorm 折叠（BN Folding）在 QAT 训练与推理期的工程陷阱

推理部署时，`Conv + BN` 必定融合成单个卷积，其等效权重与偏置为：

$$W_{\text{fold}} = \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} W, \qquad b_{\text{fold}} = \beta - \frac{\gamma \mu}{\sqrt{\sigma^2 + \epsilon}}$$

**问题在于：QAT 训练阶段如果直接先量化 $W$ 再过 BN，推理折叠后的 $W_{\text{fold}}$ 尺度发生剧变，量化误差与训练模拟完全对不上！** 因此 QAT 必须在训练前向就**模拟 BN 折叠后的权重去伪量化**。

### 3.1 训练期「统计量抖动（Running-Stats Jitter）」陷阱

在训练期，每个 mini-batch 的批次标准差 $\sigma_B$ 存在随机噪声，而滑动平均标准差 $\sigma_{\text{EMA}}$ 是平滑的：
- **错误做法 A（纯用 $\sigma_B$ 折叠量化）**：每个 step 折叠权重剧烈跳变，量化格点来回漂移，梯度噪声极大。
- **错误做法 B（纯用 $\sigma_{\text{EMA}}$ 折叠量化）**：前向实际归一化需要用 $\sigma_B$ 才能维持 BN 的正则化与无偏梯度，若直接用 $\sigma_{\text{EMA}}$ 会导致训练不稳定甚至发散。

### 3.2 工业界标准解：双前向 / EMA 校正缩放（Jacob et al., 2018）

PyTorch `nn.intrinsic.qat.ConvBn2d` 与 NVIDIA TensorRT QAT 采用**EMA 量化 + 批次校正**机制：

```
前向阶段（Training）：
  1. 先用未量化权重 W 跑一次标准 Conv 得到 y_raw，仅用于计算当前 batch 的 (μ_B, σ_B) 并更新 (μ_EMA, σ_EMA)
  2. 用平滑的 σ_EMA 构造待量化折叠权重： W_fold = (γ / σ_EMA) * W
  3. 对 W_fold 执行伪量化：              W_q = FakeQuant(W_fold)
  4. 用 W_q 做真实前向卷积，再乘以校正系数 (σ_EMA / σ_B) 还原 batch 归一化统计：
        y_out = (σ_EMA / σ_B) * Conv(x, W_q) + β - γ * μ_B / σ_B
```

| QAT 训练阶段 | BN 状态控制 | 目的 |
|---|---|---|
| **前 70% Epoch** | 开启 EMA 校正 BN 折叠，正常更新 `running_mean/var` | 兼顾梯度无偏与量化格点平稳 |
| **后 30% Epoch** | **冻结 BN（`bn.eval()` / `freeze_bn_stats`）**，直接用固定 $\sigma_{\text{EMA}}$ 折叠 | 彻底消除 $\sigma_B/\sigma_{\text{EMA}}$ 抖动，使训练前向与最终导出推理图**比特级对齐** |
| **最后 5~10% Epoch** | 同时冻结激活 Observer 范围（`disable_observer`） | 锁定所有量化 Scale，仅微调权重做精细对齐 |

---

## 4. 为什么 QAT 学习率通常必须比预训练小 10 倍？

实践铁律：如果 FP32 预训练初始学习率为 `1e-3`（或微调为 `1e-4`），QAT 起始学习率通常设为 **`1e-4 ~ 1e-5`（缩小约 10 倍）**，且必须从已收敛的 FP32 Checkpoint 启动，原因有三：
1. **保护已收敛的损失盆地（Loss Basin）**：QAT 并非重新学习特征表示，而是在原最优解邻域内微调权重，寻找「对量化格点平坦」的局部极小值；大学习率会瞬间把模型踢出原盆地。
2. **抑制 STE 偏差放大与跨格震荡**：在 4-bit 下步长 $s$ 很粗，过大更新步长 $\eta g$ 会让大量权重一步跨越多个量化台阶，导致前向输出突变、STE 梯度估计彻底失效。
3. **防止量化范围 Observer 剧烈膨胀**：激进权重更新会在前几个 step 引发异常激活峰值，立刻把 EMA/MinMax 激活校准范围撑大数倍，反而把主体精度毁掉。

---

## 5. 面试高频深挖 Q&A

1. **Q：为什么 QAT 几乎从不从随机初始化（From Scratch）直接训练，而总是先 FP32 收敛再 QAT 微调？**
   - **答**：训练初期权重与激活分布剧烈变动，伪量化引入的高方差噪声和 STE 偏差会严重破坏早期特征提取与梯度方向，导致收敛极慢甚至最终精度显著落后。先 FP32 训练好再做 5%~10% 步数的 QAT 微调，既省算力又精度最高。
2. **Q：QAT 训练完导出到 TensorRT 时，为什么要把 `FakeQuant` 拆成 `Q + DQ` 节点而不是在 PyTorch 里直接存 INT8？**
   - **答**：TensorRT 的 Explicit Quantization 模式依赖 ONNX 图中的 `QuantizeLinear (Q)` 与 `DequantizeLinear (DQ)` 节点及其 `scale/zero_point` 属性来推导整图精度流与算子融合策略；保留 Q/DQ 既不丢失浮点层的混合精度灵活性，又让 TensorRT Compiler 自主决定在哪些内核边界消除冗余转换。
3. **Q：LayerNorm / RMSNorm（Transformer）也需要像 BatchNorm 一样做折叠吗？**
   - **答**：不需要且**不能**像 BN 那样把均值/方差静态折叠进权重，因为 LN/RMSNorm 的统计量是按每个 Token 动态计算的；不过它的可学习仿射参数 $\gamma$ 可以像 SmoothQuant 那样与后续 Linear 权重做等效缩放吸收。
