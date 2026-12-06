# CUDA 进阶专题：PTQ 校准算法深挖与长尾精度保障

> 本文为 [Day 60 PTQ 校准](./README.md) 的算法数学深挖与工程排雷专题，跳过 PTQ 基本流程，重点对比 **MinMax / Percentile / KL 散度 / MSE(OMSE)** 四类校准器的数学假设与适用边界，剖析**校准集分布偏移陷阱**，并给出**基于敏感度的混合精度回退策略**。关联阅读：[Day 59 量化基础](../day59_quant_basics/README.md)｜[Day 61 QAT](../day61_qat/README.md)｜[Day 65 TensorRT 深入](../day65_tensorrt_deep/README.md)。

---

## 1. 四大 PTQ 校准算法的数学对比

校准的核心目标是在给定激活样本分布 $p(x)$ 下，求解最优截断阈值 $T^*$（以对称量化为例，$s = T / Q_{\max}$），平衡[Day 59 专题](../day59_quant_basics/CUDA-进阶专题-定点量化误差来源与整数矩阵乘展开.md)推导的舍入误差与裁剪误差。

| 校准算法 | 优化目标 / 阈值公式 | 数学偏好 | 典型翻车场景 | 校准耗时 |
|---|---|---|---|---|
| **MinMax** | $T = \max_i |x_i|$ | 零裁剪误差，完全妥协于极值 | LLM 离群通道、检测头大响应值 | 极快 $O(N)$ |
| **Percentile** | $\mathbb{P}(|X| \le T) = p\ (99.9\% / 99.99\%)$ | 强制丢弃固定比例尾部质量 | 极度稀疏但关键的极值（如目标检测框坐标、Attention Sink） | 快（需排序或直方图） |
| **KL-Divergence** | $\arg\min_T D_{\text{KL}}(P_T \,\|\, Q_T)$ | 最小化相对熵（信息论编码损失） | 强零值尖峰（ReLU 后大量 0）、低比特（$\le 4\text{ bit}$）直方图空桶 | 中（2048 桶遍历） |
| **MSE / OMSE** | $\arg\min_T \mathbb{E}[(x - Q_T(x))^2]$ | 最小化输出 L2 重建误差 | 对大值误差施加平方惩罚，可能牺牲小幅值精细度 | 中~慢（网格搜索/黄金分割） |

### 1.1 TensorRT Entropy II（KL 散度）的 4 个底层实现细节

工业界最常用的 TensorRT `IInt8EntropyCalibrator2` 并非简单计算两个概率向量的 KL，其算法细节直接决定成败：

```
FP32 激活流 ──► 2048-bin 精细直方图 H (统计 |x| 或有符号分布)
                     │
                     ▼ 遍历截断 bin 索引 i ∈ [128, 2047]
        ┌────────────┴────────────┐
        ▼                         ▼
   构造参考分布 P：           构造量化分布 Q：
   1. 取 H[0..i-1]            1. 将 H[0..i-1] 均匀合并到 128 个量化桶
   2. 把尾部 sum(H[i..2047])  2. 将每桶总质量均分回原始非零 bin（Expansion）
      全部叠加到边界桶 P[i-1]    ★ 关键：仅向原始非零 bin 展开，零 bin 保持 0！
   3. 归一化得 P              3. 归一化得 Q
        └────────────┬────────────┘
                     ▼
             计算 KL(P || Q) = Σ P[k] log(P[k]/Q[k])，取最小者对应的 i*
```

- **为何必须「只向非零 bin 展开」？** 若某区间原始计数为 0，强行把量化桶质量平均分给空 bin 会人为制造大量 `P[k]=0, Q[k]>0` 的质量泄漏，导致 KL 严重失真。
- **零尖峰陷阱**：ReLU/GELU 输出中超过 50% 的值恰为 0，`H[0]` 质量极大，会压低尾部桶的相对权重。TensorRT 实操中常通过剔除或忽略纯零区间，或在 Transformer 中改用 **Percentile (99.99%) / MinMax + 敏感层回退**。

### 1.2 OMSE（解析最优 MSE）与 $L_p$ 范数推广

若激活近似服从标准正态分布 $\mathcal{N}(0, \sigma^2)$，可对 $\mathbb{E}[(x - Q_T(x))^2]$ 求导直接得到理论最优裁剪系数 $\alpha^* = T^* / \sigma$（Banner et al., ACIQ / OMSE）：

| 位宽 | 高斯分布最优截断 $\alpha^* = T^*/\sigma$ | 拉普拉斯分布最优截断 $T^*/b$ |
|---|---|---|
| **INT8** | $\approx 3.89\sigma \sim 4.0\sigma$（MinMax 在 $10^6$ 样本下可达 $5.2\sigma$） | $\approx 7.8b$ |
| **INT4** | $\approx 2.51\sigma$（丢弃约 1.2% 尾部换取主体精度翻倍） | $\approx 5.0b$ |
| **INT2** | $\approx 1.71\sigma$ | $\approx 2.8b$ |

更进一步，BRECQ / EasyQuant 等工作发现，激活重建误差采用 **$L_{2.4}$ 范数**（$\min_T \|x - Q_T(x)\|_{2.4}^{2.4}$）在多类 CNN/ViT 上比纯 $L_2$ 更贴合最终 Task Loss——因为略高于 2 的指数能在保住主体精度的同时，对高幅值特征给予适度保护。

---

## 2. 校准集分布偏移（Calibration Shift）四大工程陷阱

PTQ 的最大隐蔽风险在于「离线校准看起来没掉点，上线真实流量崩盘」：

1. **领域与长尾场景缺失**：自动驾驶感知模型若仅用晴天白天样本校准，夜间高光眩光或雨雾低对比度图像会触发严重 Clipping；LLM 若仅用英文维基（WikiText-2）校准，部署到代码生成或中文长文本时，特定 Token 激活幅值骤增导致 PPL 飙升。
2. **序列长度偏移（LLM 专属）**：短序列（如 128 tokens）校准出的 Attention 激活范围，在推理 8K/32K 长上下文时会发生 Softmax 熵变与残差流幅值漂移，导致静态激活 Scale 全面失准。
3. **预处理与 BatchNorm 状态不一致**：校准脚本漏掉 `model.eval()`（导致 Dropout 开启、BN 统计被污染），或图像归一化均值/方差与线上 C++ 前处理相差 `1/255`，都会让收集到的激活直方图完全作废。
4. **校准样本过少引发方差震荡**：对于 MinMax/99.99% Percentile，16 张图极易漏掉关键通道的真实极值；工程经验通常需要 **128 ~ 512 条覆盖各业务子分布的独立样本**，并检查连续两个校准批次的阈值变动率（要求 `< 2%`）。

---

## 3. 基于敏感度分析的混合精度回退（Mixed-Precision Fallback）

并非所有层对 INT8/INT4 具有相同容忍度。工业界标准做法是**逐层敏感度排序 + 按预算回退 FP16**。

### 3.1 逐层敏感度评估流程（Leave-One-In Quantization）

每次**仅将第 $l$ 层量化为 INT8，其余所有层保持 FP16/FP32**，在验证集上测量输出退化（如 Cosine Similarity、SQNR 或 Task Metric 下降 $\Delta \text{Acc}_l$）：

```python
# 逐层量化敏感度扫描伪代码（用于定位罪魁祸首层）
sensitivity = {}
fp_logits = run_inference(model_fp16, val_loader)
for name, layer in quantizable_layers(model_fp16):
    enable_fake_quant(layer, bits=8)
    q_logits = run_inference(model_fp16, val_loader)
    disable_fake_quant(layer)
    # 亦可用 KL(fp_logits || q_logits) 或最终指标跌落值
    cos_sim = F.cosine_similarity(fp_logits.flatten(), q_logits.flatten(), dim=0)
    sensitivity[name] = (1.0 - cos_sim.item())
# 按敏感度从高到低排序，优先把 Top-K 敏感层回退到 FP16
fallback_layers = sorted(sensitivity, key=sensitivity.get, reverse=True)
```

### 3.2 为什么「首层、末层与特定算子」必须优先保 FP16？

- **首层（First Conv / Patch Embed）**：输入通道极少（如 RGB 3 通道），计算量占比不足整网 1%~3%，但任何量化误差都会在后续数十层中逐级放大，回退 FP16 几乎**零延迟代价、极大精度收益**。
- **末层（Classifier Head / LM Head / 检测回归头）**：直接决定最终 Logits 排序或回归坐标，没有后续非线性层做冗余纠错，微小舍入误差即可翻转 Top-1 预测或造成目标框抖动。
- **高动态范围算子**：Depthwise Conv（每通道仅 9 个参数，方差极大、极易量化崩盘）、LayerNorm/RMSNorm、Softmax、Residual Add 入口，以及 LLM 中出现极端离群值的少数 `down_proj` 层，通常强制保持 FP16/BF16。

---

## 4. 面试高频深挖 Q&A

1. **Q：为什么 TensorRT 中 Percentile 99.99% 有时比官方默认的 KL 熵校准效果更好？**
   - **答**：KL 校准依赖 2048 桶直方图与信息熵度量，在激活呈现强零峰（ReLU）或极端双峰/长尾分布（ViT/LLM）时，容易为了拟合高密度区而过度激进地截断尾部；Percentile 99.99% 不受零峰权重干扰，阈值更平滑可控，尤其在 Transformer 类模型中表现更稳健。
2. **Q：混合精度回退时，为什么回退某一层后，整体延迟反而变慢了？**
   - **答**：引入了额外的 **Q/DQ（Quantize/Dequantize）格式转换与 Reformat 节点**，打断了 TensorRT 的 INT8 层融合（Layer Fusion）。如果回退层位于两层 INT8 之间，多出来的 `INT8 -> FP16 -> INT8` 访存重排开销可能超过该层本身的算力开销，必须结合 Profiling（见 [Day 65 专题](../day65_tensorrt_deep/CUDA-进阶专题-TensorRT自定义PluginV3与动态Shape排错.md)）联合评估延迟与精度。
3. **Q：逐层敏感度扫描（只量化单层）有什么理论盲区？**
   - **答**：它忽略了**层间误差耦合（Inter-layer Error Coupling）**。两层单独量化可能都只掉 0.1%，但同时量化可能产生同向误差叠加掉 2%。更严谨的做法是结合二阶 Hessian 迹（如 HAWQ-V2：$\text{Tr}(H_l) \cdot \|W_l - Q(W_l)\|_2^2$）或贪心累积回退校验。
