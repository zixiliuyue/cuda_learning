# CUDA 进阶专题：扩展性评估方法论与全局 Batch 缩放律

> 导航：[本天实验](./README.md) · [Day 74 3D/4D 混合并行](../day74_3d_parallel/CUDA-专题-3D与4D混合并行硬件拓扑映射法则.md) · [Day 79 MFU 与慢节点定位](../day79_train_profiling/CUDA-进阶专题-万卡集群MFU精算与Straggler慢节点定位.md)

---

## 一、强扩展（Strong Scaling）vs 弱扩展（Weak Scaling）方法论

| 维度 | 定义（卡数 $N_0 \to N$） | 并行效率公式 | 揭示的核心系统矛盾 |
| :--- | :--- | :---: | :--- |
| **强扩展** | **固定 $B_{\text{global}}$**，增卡缩单步耗时 | $E_{\text{strong}} = \dfrac{N_0 T(N_0)}{N T(N)}$ | 微批数 $m$ 枯竭致 **PP 气泡爆炸**、小矩阵算力塌陷、延迟 $\alpha$ 暴露 |
| **弱扩展** | **固定单卡 $B_{\text{local}}$**（$B_{\text{global}}\propto N$） | $E_{\text{weak}} = \dfrac{\text{TPS}(N)}{(N/N_0)\text{TPS}(N_0)}$ | 剥离算力缩水，纯测 **跨机集合通信、IB 拥塞、Straggler 与存储抖动** |

> **核心警示**：弱扩展 96% 只说明系统吞吐线性，绝不代表端到端 **Time-to-Train** 快了同倍数！一旦 $B_{\text{global}}$ 撞穿算法**临界批次（Critical Batch Size）**，多烧的卡根本换不来 Loss 下降。

---

## 二、临界批次（$B_{\text{crit}}$）与学习率缩放律

OpenAI（McCandlish et al., 2018）用**梯度噪声尺度**刻画临界批次：$B_{\text{crit}} \approx B_{\text{noise}} = \frac{\text{tr}(\Sigma)}{\|\nabla \mathcal{L}\|^2}$。达到目标 Loss 所需总步数 $S(B)$ 与总样本计算量 $E(B)=B\cdot S(B)$ 满足帕累托双曲律：

$$S(B) = S_{\min}\left(1 + \frac{B_{\text{crit}}}{B}\right), \qquad E(B) = E_{\min}\left(1 + \frac{B}{B_{\text{crit}}}\right)$$

```text
总计算量 E(B)
  ▲                           ╱ 【算力浪费区 B >> B_crit】：批翻倍几乎不减步数，白烧钱！
2E_m┤..................● (甜点拐点 B = B_crit)
E_m ┼───────────'--'          【线性高效区 B << B_crit】：批翻倍步数精准减半
    └──────────────────┴────────────────────▶ Global Batch Size B
                     B_crit
```

- **Batch Size Ramp-up**：随训练深入梯度幅值 $\|\nabla \mathcal{L}\|$ 变小，$B_{\text{crit}}$ **自然持续增大**！因此 Llama-3 / DeepSeek-V3 前期用小 GBS（4M tokens）保样本效率，中后期逐步爬坡至 16M–60M tokens 喂饱万卡。
- **学习率缩放规则（Batch 放大 $k$ 倍）+ Warmup**：
  - **SGD**：理论**线性缩放**（$\eta \propto k$）；
  - **AdamW**：因二阶矩 $\sqrt{\hat{v}}$ 逐坐标归一化，理论服从**平方根缩放**（$\eta \propto \sqrt{k}$，经验 $k^{0.5}\sim k^{0.7}$），并需按 $\beta_2^{\text{new}} = \beta_2^k$ 保持相同的 token 级记忆窗口；
  - **Linear Warmup**：初期随机权重处 Hessian 最大特征值极高，直接施加大批高学习率会瞬间发散，必须线性预热滑入平坦盆地。

| 优化器 / 策略 | Batch 放大 $k\times$ 时的调参法则 | 越过 $B_{\text{crit}}$ 的典型病症 |
| :--- | :--- | :--- |
| **SGD + Momentum** | $\eta' = k \cdot \eta$ + Linear Warmup | 泛化差距拉大、后期 Loss 震荡不降 |
| **AdamW（LLM 主力）** | $\eta' \approx \sqrt{k} \cdot \eta$，$\beta_2' = \beta_2^k$ + Warmup | 同 Token 数下验证集 PPL 显著劣于小批基准 |
| **GBS Ramp-up** | 随 Loss 下降分段放大（如 `4M → 16M → 60M`） | 兼顾初期样本收敛效率与中后期万卡满载吞吐 |

---

## 三、真实集群“次线性衰减”四大根因排查

1. **存储与 DataLoader 惊群饥饿**：千机同时打开 Lustre/S3 碎文件打爆 MDS IOPS → 改用顺序大文件切片 + 本地 NVMe 缓存 + 异步多进程预取；
2. **同步 Checkpoint 写盘长尾尖刺**：TB 级优化器状态同步落盘令万卡停机数分钟 → **Async Checkpointing**（秒级拷入主机 Pinned RAM 后即刻续训，后台流式刷盘）；
3. **硬件离散度极值放大**：单卡 1% 时间过热降频/ECC 纠错，在 2048 卡同步训练下几乎**步步必撞慢卡**；
4. **ECMP 路由哈希碰撞**：多流跨 Spine 撞上同一上行链路触发 PFC 风暴 → 开启 IB Adaptive Routing + Rail-Optimized 拓扑对齐。

---

## 四、高频面试追问（Interview Follow-ups）

1. **Q：2048 卡训 7B 模型怎么避免纯 DP 撞穿 $B_{\text{crit}}$？**  
   A：把多余卡投向不增 GBS 的维度：长文开 CP=8/16、短文开适度 TP/PP 走强扩展，或拆分为多组并行超参实验。
2. **Q：如何在训练日志里低成本实时估算当前阶段的 $B_{\text{crit}}$？**  
   A：在同一权重上对比微批梯度 $g_s$（批 $B_s$）与全局聚合梯度 $g_l$（批 $B_l$）的范数平方：$\hat{B}_{\text{noise}} = \frac{(\|g_s\|^2 - \|g_l\|^2)/(1/B_s - 1/B_l)}{(B_l\|g_l\|^2 - B_s\|g_s\|^2)/(B_l - B_s)}$，几乎零额外开销。
3. **Q：为什么有时 MFU 稳定 50%，但集群实际训练成本却贵了一倍？**  
   A：盲目把 GBS 推远超 $B_{\text{crit}}$ 虽然拉高了单步系统 MFU，却把统计收敛效率砍掉一半（相同 Loss 需要 2× tokens）。
