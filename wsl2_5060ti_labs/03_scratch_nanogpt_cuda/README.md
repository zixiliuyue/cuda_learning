# 专题三：从零手搓现代 LLM 与底层 Triton 算子

> **目标**：不依赖现成大模型库封装，亲手用 PyTorch + Triton 实现 **RoPE + RMSNorm + GQA + SwiGLU + KV Cache**，并在 RTX 5060 Ti 16GB 上完成从零预训练与采样验证。

---

## 16GB 显存四档训练预设

| Preset | 参数规模 | 显存优化策略 | 预期显存占用 | 适用目的 |
| :--- | :--- | :--- | :--- | :--- |
| `smoke` | ~1M | 基础 BF16 | < 0.3 GB | 十秒内验证代码逻辑与 Loss 下降 |
| `tiny` | ~15M | BF16 + SDPA | ~1.2 GB | 周末快速观察中文续写收敛效果 |
| `small` | ~110M | GPT-2 Small 量级 | ~4–6 GB | 对比 `torch.compile` 与 Triton RMSNorm 吞吐 |
| `medium` | ~350M | **Activation Checkpointing** | ~9–12 GB | 实战重算显存换容量的经典平衡 |

---

## 快速运行命令

```bash
# 1. 冒烟验证（10 秒跑通前反向与 KV-Cache 采样）
python wsl2_5060ti_labs/03_scratch_nanogpt_cuda/train_scratch.py --preset smoke

# 2. 周末实战：15M 模型 + 开启 Triton Fused RMSNorm（仅 WSL2/Linux GPU）
python wsl2_5060ti_labs/03_scratch_nanogpt_cuda/train_scratch.py --preset tiny --steps 300 --use-triton

# 3. 单独测试 Triton Fused RMSNorm 与 PyTorch 原生实现的速度与精度对比
python wsl2_5060ti_labs/03_scratch_nanogpt_cuda/triton_fused_ops.py --dim 1024 --seq-len 1024
```
