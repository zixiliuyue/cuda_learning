# 微调专题 B：大模型图片生成微调（SD1.5 / SDXL / FLUX.1 LoRA & DreamBooth）

> **定位**：专门面向**图像生成风格定制与主体绑定（DreamBooth / LoRA）**的微调专题，内含 16GB 显存专属的“预编码缓存卸载 + 4-bit/8-bit 量化训练”流水线、训练中定时出图预览、同种子微调前后对比以及 ComfyUI 接入指南。

---

## 三档模型选型对比（16GB 显存）

| 模式 | 基座模型 | 下载体量 | 预期峰值显存 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `--mode sd15` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | ~4 GB | **~4–5 GB** | 周末最快跑出真实画风/主体变化，免授权壁垒 |
| `--mode sdxl` | `stabilityai/stable-diffusion-xl-base-1.0` | ~7 GB | **~7–9 GB** | 1024px 高画质二次元/写实画风与插画微调 |
| `--mode flux` | `FLUX.1-schnell` (免协议) / `FLUX.1-dev` | ~24+ GB | **~12–14.5 GB** | 文字渲染与构图最强的 DiT 架构（512px + 4-bit NF4） |

---

## 快速运行命令

```bash
# 1. 离线冒烟测试（20 秒验证去噪训练、step 预览图输出与左右对比网格）
python wsl2_5060ti_labs/02_image_gen_finetune/train_image_lora.py --mode smoke --sample-every 3
python wsl2_5060ti_labs/02_image_gen_finetune/infer_compare_grid.py

# 2. 【最推荐新手先跑】SD 1.5 轻量实战（每 50 步在 outputs/image_lora/samples/ 保存过程图）
python wsl2_5060ti_labs/02_image_gen_finetune/train_image_lora.py \
  --mode sd15 --resolution 512 --max-steps 150 --sample-every 50 \
  --instance-prompt "sks_geom minimalist vector art" --hf-endpoint https://hf-mirror.com
python wsl2_5060ti_labs/02_image_gen_finetune/infer_compare_grid.py \
  --prompt "sks_geom minimalist geometric golden cat icon on cream paper" \
  --hf-endpoint https://hf-mirror.com

# 3. SDXL / FLUX.1 LoRA 实战（FLUX 默认使用免登录 schnell；若已签 dev 协议可加 --flux-variant dev）
python wsl2_5060ti_labs/02_image_gen_finetune/train_image_lora.py \
  --mode sdxl --resolution 512 --max-steps 150 --sample-every 50 --hf-endpoint https://hf-mirror.com
python wsl2_5060ti_labs/02_image_gen_finetune/train_image_lora.py \
  --mode flux --flux-variant schnell --resolution 512 --max-steps 120 --hf-endpoint https://hf-mirror.com
```

---

## 训练好的 LoRA 如何放进 ComfyUI 使用？

1. 训练完成后，权重保存在 `wsl2_5060ti_labs/02_image_gen_finetune/outputs/image_lora/lora_weights/pytorch_lora_weights.safetensors`。
2. 复制并重命名到 ComfyUI 的 LoRA 目录（示例）：
   ```bash
   cp wsl2_5060ti_labs/02_image_gen_finetune/outputs/image_lora/lora_weights/pytorch_lora_weights.safetensors \
      ~/ComfyUI/models/loras/my_5060ti_style_lora.safetensors
   ```
3. 在 ComfyUI 工作流里于 `Load Checkpoint` 后串联 **`Load LoRA`** 节点（`strength_model` 建议从 `0.7 ~ 1.0` 起步），并在正面提示词中加入训练时使用的触发词（默认 `sks_geom`）。
