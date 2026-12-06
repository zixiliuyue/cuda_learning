# CUDA 进阶专题：推理权重量化与 KV Cache 量化精度诊断

> 关联：[Day 53 README](./README.md) · Roofline 原理：[Day 48 Prefill/Decode 算术强度](../day48_transformer_decoder/CUDA-进阶专题-Prefill与Decode计算本质与算术强度对比.md) · KV 显存：[Day 49 KV Cache 与 MLA](../day49_kv_cache/CUDA-进阶专题-KV-Cache显存精算与MHA到MLA压缩演进.md)

---

## 一、W4A16 vs W8A8：何时「仅权重量化」赢，何时「全量化」反超？

生产量化核心分两派：**W4A16**（AWQ/GPTQ/Marlin：INT4 存权重、寄存器在线反量化、FP16 Tensor Core 算）与 **W8A8**（FP8 E4M3 / SmoothQuant INT8：权重与激活均 8-bit、直接调用 2× 峰值的 FP8/INT8 Tensor Core）。

对线性层 $Y=XW$（$W \in \mathbb{R}^{d\times d}$，当前步总 token 数 $M$，$C_{\text{FP8}} \approx 2 C_{\text{FP16}}$），单步时间下界为：

$$T_{\text{W4A16}}(M) = \max\!\left(\frac{0.5 d^2}{\text{BW}},\; \frac{2 M d^2}{C_{\text{FP16}}}\right), \qquad T_{\text{W8A8}}(M) = \max\!\left(\frac{1.0 d^2}{\text{BW}},\; \frac{2 M d^2}{C_{\text{FP8}}}\right)$$

```text
  单步耗时 T
    ▲                              ╱ W4A16 (撞上 FP16 算力墙，斜率是 FP8 的 2 倍!)
    │                    ╱───────╱── W8A8  (FP8 Tensor Core 算力翻倍!)
    │  W8A8 带宽平台 ────╱     ╳  ← 反转点 M_cross ≈ 0.5 * I*_FP16 (H100 理论 ~148，
    │  W4A16 带宽平台 ────────╱      计入 Marlin 反量化开销后实测约 M ≈ 96~128!)
    └──────────────────┴─────┴───────────────► 总 Token 数 M (Batch × Seq)
                      M≈74  M_cross
```

| 场景 | 总 Token 数 $M$（H100） | 胜出方案 | 原因 |
| :--- | :---: | :---: | :--- |
| **低并发 Decode / 端侧部署** | $M < 100$ | **W4A16 (AWQ/Marlin)** | 权重流量仅为 FP8 一半（FP16 的 1/4），且可将 70B 压进双卡 |
| **高并发 Decode / Chunked Prefill** | $M > 128$ | **W8A8 (FP8)** | W4A16 撞上 FP16 算力上限与反量化 ALU 开销，被 FP8 2× 算力反超 |
| **长文本 Prefill** | $M \gg 512$ | **W8A8 (FP8)** | 全程 Compute-Bound，FP8 吞吐稳压 W4A16 约 **1.7× ~ 2.0×** |
| **Blackwell (RTX 50 / B200)** | 全区间 | **NVFP4 (W4A4)** | 硬件原生微缩放 FP4 Tensor Core，兼得 4-bit 带宽与 4× 算力 |

---

## 二、KV Cache 量化（FP8 / INT8）与 Attention Sink 保护

开启 8-bit KV Cache 可直接令最大并发翻倍、Decode Attention 带宽减半，但 Key 与 Value 分布迥异（KIVI, ICML'24）：
- **Key（极难）**：存在固定 **Channel-wise 异常值**（某些通道在所有 token 上幅值大 10×~100×），叠加 RoPE 旋转后更尖锐；
- **Value（较易）**：通道分布平滑，仅按 **Token** 出现偶发尖刺。

| KV 量化策略 | 缩放粒度 | 流式 Decode 友好度 | 精度表现 |
| :--- | :--- | :--- | :--- |
| **Per-Tensor 静态 FP8** | 每层 1 个 FP32 scale | 零额外显存，直通 FA3/FlashInfer | 必须离线校准；直接 `scale=1.0` 易溢出/掉点 |
| **Per-Token / Per-Head 动态 FP8/INT8** | 每 `(token, head)` 1 个 scale | **极佳**（新 token 到来即算即写） | E4M3 非线性动态范围广，8B~70B 几乎无损 |
| **Per-Channel Key + 残差滑窗 (KIVI)** | Key 按通道分组 + 近期留 FP16；Value 按 Token | 需维护近期 FP16 Residual Buffer | **将 KV 压至 INT4/INT2 仍保长文精度的唯一路线** |

### Attention Sink Tokens 保护铁律
序列前 **1~4 个初始 Token**（`<BOS>` / System 首词）虽无强语义，却吸收高达 **30%~70% 的 Softmax 注意力质量**。粗粒度量化 Sink Token 的 Key 会经 `exp(q·k/√d)` 指数放大导致整条序列分布崩塌——工程上**强制保留前 4 个 Sink Token 为 FP16**，显存代价 < 0.1%，即可挽回绝大部分长文精度。

---

## 三、长上下文精度诊断：为什么短文本 PPL 会「说谎」？

仅看 **WikiText-2（2K 上下文）PPL** 极度危险：短距局部预测掩盖了长程精确检索退化，且代码/数学任务中单个关键符号的 Top-1 翻转就会让整题归零。生产量化上线必须过四关：

1. **Top-K Logits KL 散度 & Top-1 Flip Rate**：比权重 MSE 敏感 100 倍；若 Top-1 翻转率 > 5%，推理链任务必然显著掉点；
2. **Per-Position NLL 衰减曲线**：分段统计 0~4K、4K~16K、16K~64K 误差，若随位置单调放大说明 Key/RoPE 量化正在漂移；
3. **精准长程检索**：**NIAH（大海捞针）** 与 **RULER**（多针/变量追踪），专杀 KV 量化失忆；
4. **敏感推理基准**：**MATH / GSM8K / LiveCodeBench** 验证自回归链式误差。

```python
def diagnose_quant_drift(logits_fp16, logits_q, bucket=1024):
    p = torch.softmax(logits_fp16, -1).clamp_min(1e-9)
    q = torch.softmax(logits_q, -1).clamp_min(1e-9)
    kl = (p * (p.log() - q.log())).sum(-1)                      # 逐位置 KL 散度
    flip = (logits_fp16.argmax(-1) != logits_q.argmax(-1)).float()
    for s in range(0, logits_fp16.size(0), bucket):
        e = min(s + bucket, logits_fp16.size(0))
        print(f"[{s:5d}:{e:5d}] KL={kl[s:e].mean():.4f} | Top1-Flip={flip[s:e].mean()*100:.2f}%")
```

---

## 四、高频面试深挖 Q&A

1. **Q：为什么 FP8（E4M3）比 INT8 更容易做到无损 W8A8 和 KV 量化？**  
   **A**：INT8 是线性均匀量化，单个 100× 异常值会把主体小值全压成 0（必须靠 SmoothQuant 迁移异常值）；FP8 E4M3 自带 4 位指数的非线性动态范围，天然同时保住大异常值与小值分辨率。
2. **Q：量化模型为何常把 `lm_head` 与 Embedding 保留 FP16？**  
   **A**：`lm_head` 直接输出最终词表 Logits，无后续层纠偏，微小量化噪声直触 Top-1 翻转；其参数占比小，留 FP16 几乎不增显存/耗时。
3. **Q：开启 vLLM `--kv-cache-dtype fp8` 却不配校准 scale 有什么隐患？**  
   **A**：FP8 E4M3 最大可表示正数仅 **448.0**，部分模型特定层 Key/Value 异常通道可能逼近或溢出 448 产生 `NaN`，或极小值落入次正规数区丢尾数——务必用动态 per-head scale 或业务语料校准 scale。
