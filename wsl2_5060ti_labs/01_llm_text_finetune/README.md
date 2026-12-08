# 微调专题 A：大模型文本输出微调（Full SFT / QLoRA / DPO / GRPO / VLM→Text）

> **定位**：专门面向**文本生成与对齐**的微调专题，完整覆盖 RTX 5060 Ti 16GB 在 0.5B 全量 SFT、7B~14B 4-bit QLoRA、DPO 偏好对齐、**GRPO 推理强化微调**、7B VLM 图文理解以及 **LLaMA-Factory** 模板的全套实战。  
> **显存边界**：32B / 70B 仅 4-bit 权重即接近或超过 16GB，会溢出到内存导致速度骤降，本专题全部档位均严控在 16GB 安全线内。

---

## 16GB 显存选型矩阵

| 脚本与模式 | 代表模型 | 核心减负策略 | 实测预期峰值显存 |
| :--- | :--- | :--- | :--- |
| `train_sft_qlora.py --mode full_sft` | `Qwen/Qwen2.5-0.5B~1.5B-Instruct` | BF16 + 梯度检查点 + `adamw_bnb_8bit` | ~6–12 GB |
| `train_sft_qlora.py --mode qlora` | `Qwen/Qwen2.5-7B-Instruct` / `Llama-3.1-8B` | **4-bit NF4 + `paged_adamw_8bit`** | ~10–13 GB |
| `train_sft_qlora.py --mode qlora` | `Qwen/Qwen2.5-14B-Instruct` | 4-bit NF4 + `batch_size=1` + `max_seq_len=1024` | ~13.5–14.8 GB |
| `train_dpo.py` | `Qwen/Qwen2.5-7B-Instruct` | 4-bit QLoRA + `disable_adapter()` 免加载参考模型 | ~11–13.5 GB |
| `train_grpo.py` | `Qwen/Qwen2.5-1.5B~3B-Instruct` | 4-bit QLoRA + 规则奖励 + 关闭额外 vLLM 进程 | ~7–12 GB |
| `train_vlm_text_qlora.py` | `Qwen/Qwen2.5-VL-7B-Instruct` / `3B` | 4-bit QLoRA + `max_pixels=512*28*28` 限像素 | ~11–14.5 GB |
| [`llamafactory/`](llamafactory/README.md) | `Qwen/Qwen2.5-7B-Instruct` | 一键 YAML + WebUI (`localhost:7860`) | ~10–13 GB |

---

## 快速命令示例

### 1. 离线冒烟验证（零下载、几十秒跑通）

```bash
python wsl2_5060ti_labs/01_llm_text_finetune/train_sft_qlora.py --mode qlora --smoke-test
python wsl2_5060ti_labs/01_llm_text_finetune/eval_and_merge.py \
  --merge-dir wsl2_5060ti_labs/01_llm_text_finetune/outputs/sft_run/merged
python wsl2_5060ti_labs/01_llm_text_finetune/train_dpo.py --smoke-test
python wsl2_5060ti_labs/01_llm_text_finetune/train_grpo.py --smoke-test
python wsl2_5060ti_labs/01_llm_text_finetune/train_vlm_text_qlora.py --smoke-test
```

### 2. 周末真实训练（加 `--hf-endpoint https://hf-mirror.com` 走国内镜像）

```bash
# (A) 0.5B 全量微调（Full SFT）
python wsl2_5060ti_labs/01_llm_text_finetune/train_sft_qlora.py \
  --mode full_sft --model-id Qwen/Qwen2.5-0.5B-Instruct --epochs 3 --hf-endpoint https://hf-mirror.com

# (B) 7B / 14B 4-bit QLoRA 指令微调 + 16GB 安全对比合并（4-bit 对比 + CPU 内存 BF16 合并）
python wsl2_5060ti_labs/01_llm_text_finetune/train_sft_qlora.py \
  --mode qlora --model-id Qwen/Qwen2.5-7B-Instruct --max-seq-len 1024 --epochs 3 --hf-endpoint https://hf-mirror.com
python wsl2_5060ti_labs/01_llm_text_finetune/eval_and_merge.py \
  --eval-4bit --merge-device cpu \
  --merge-dir wsl2_5060ti_labs/01_llm_text_finetune/outputs/sft_run/merged \
  --hf-endpoint https://hf-mirror.com

# (C) 7B DPO 偏好对齐 & 1.5B GRPO 规则奖励推理强化微调
python wsl2_5060ti_labs/01_llm_text_finetune/train_dpo.py \
  --model-id Qwen/Qwen2.5-7B-Instruct --epochs 2 --hf-endpoint https://hf-mirror.com
python wsl2_5060ti_labs/01_llm_text_finetune/train_grpo.py \
  --model-id Qwen/Qwen2.5-1.5B-Instruct --num-generations 4 --epochs 2 --hf-endpoint https://hf-mirror.com

# (D) 多模态 VLM（图文输入 -> 文本输出）
python wsl2_5060ti_labs/01_llm_text_finetune/train_vlm_text_qlora.py \
  --model-id Qwen/Qwen2.5-VL-7B-Instruct --max-pixels 401408 --hf-endpoint https://hf-mirror.com
```
