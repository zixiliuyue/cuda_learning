#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向一（文本输出微调）：多模态视觉语言模型 VLM（图文输入 -> 文本输出）QLoRA 微调。

目标模型：Qwen/Qwen2.5-VL-7B-Instruct 或 Qwen/Qwen2.5-VL-3B-Instruct。
16GB 显存核心技巧：
  1. 在 AutoProcessor 上显式限制 min_pixels / max_pixels（如 512*28*28），避免高清图片
     切出数千个视觉 Token 撑爆注意力激活显存；
  2. 4-bit NF4 QLoRA + gradient_checkpointing + 8-bit AdamW；
  3. --smoke-test 模式离线生成几何图文问答对，借助 VisionEncoderDecoder (ViT + Qwen2)
     在无外网环境下真实跑通“图像特征编码 -> 文本自回归 Loss 反向传播 -> Adapter/模型保存”闭环。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

LABS_ROOT = Path(__file__).resolve().parents[1]
if str(LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(LABS_ROOT))
CURR_DIR = Path(__file__).resolve().parent
if str(CURR_DIR) not in sys.path:
    sys.path.insert(0, str(CURR_DIR))

import common_utils  # noqa: E402
import llm_finetune_common as lfc  # noqa: E402


def prepare_synthetic_vlm_samples(out_dir: Path) -> list[tuple[Path, str, str]]:
    """生成离线图文问答样例（图片 + 提问 -> 期望文本答案）。"""
    from PIL import Image, ImageDraw

    img_dir = common_utils.ensure_dir(out_dir / "synthetic_vlm_images")
    specs = [
        ("red_circle.png", (245, 240, 228), (210, 50, 45), "circle", "图中有几个红色圆形？", "图中有一个位于画面中央的红色圆形。"),
        ("blue_square.png", (240, 244, 250), (45, 95, 210), "square", "请描述图中的几何图形与颜色。", "画面中是一个蓝色正方形，背景为浅灰白色。"),
        ("green_triangle.png", (240, 248, 240), (40, 160, 80), "triangle", "图片中央的图形是什么？", "图片中央是一个绿色等腰三角形。"),
    ]
    samples: list[tuple[Path, str, str]] = []
    for fname, bg, fg, shape, question, answer in specs:
        img = Image.new("RGB", (224, 224), bg)
        draw = ImageDraw.Draw(img)
        if shape == "circle":
            draw.ellipse((56, 56, 168, 168), fill=fg)
        elif shape == "square":
            draw.rectangle((56, 56, 168, 168), fill=fg)
        else:
            draw.polygon([(112, 48), (48, 176), (176, 176)], fill=fg)
        p = img_dir / fname
        img.save(p)
        samples.append((p, question, answer))
    return samples


def load_vlm_manifest(manifest_path: Path) -> list[tuple[Path, str, str]]:
    """读取用户自定义 VLM 图文清单（每行 JSON：image_path, prompt, response）。"""
    items: list[tuple[Path, str, str]] = []
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        obj = json.loads(raw)
        img_p = Path(obj["image_path"])
        prompt = str(obj["prompt"]).strip()
        resp = str(obj["response"]).strip()
        if not prompt or not resp:
            raise ValueError(f"{manifest_path} 第 {line_no} 行缺少 prompt/response")
        items.append((img_p, prompt, resp))
    return items


def run_smoke_vlm(args: argparse.Namespace, dev: dict[str, Any], output_dir: Path, samples: list[tuple[Path, str, str]]) -> int:
    """离线构建 ViT + Qwen2 多模态编码器-解码器，真实执行图文前反向与 LoRA 更新。"""
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM, ViTConfig, ViTImageProcessor, ViTModel, VisionEncoderDecoderConfig, VisionEncoderDecoderModel

    print("[冒烟模式] 正在构建本地微型 ViT+Qwen2 多模态模型验证图文输入->文本输出微调...")
    tok_dir = output_dir / "smoke_vlm_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = lfc.build_offline_smoke_tokenizer([f"{q}\n{a}" for _, q, a in samples], tok_dir)

    enc_cfg = ViTConfig(
        image_size=64,
        patch_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        hidden_size=64,
        intermediate_size=128,
    )
    dec_cfg = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        is_decoder=True,
        add_cross_attention=True,
    )
    vlm_cfg = VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc_cfg, dec_cfg)
    vlm_cfg.decoder_start_token_id = tokenizer.bos_token_id
    vlm_cfg.pad_token_id = tokenizer.pad_token_id
    vlm_cfg.eos_token_id = tokenizer.eos_token_id

    model = VisionEncoderDecoderModel(config=vlm_cfg)
    # 仅为解码器注入 LoRA，模拟真实 VLM 冻结视觉主干、微调语言解码层的经典做法
    lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
    model.decoder = get_peft_model(model.decoder, lora_cfg)
    dtype = dev["amp_dtype"] if dev["cuda_available"] else torch.float32
    model = model.to(dev["device"], dtype=dtype)

    img_proc = ViTImageProcessor(size={"height": 64, "width": 64}, do_rescale=True, do_normalize=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    logger = common_utils.MetricsLogger(output_dir / "metrics.jsonl")

    steps = args.max_steps if args.max_steps > 0 else 6
    last_loss = 0.0
    for step in range(1, steps + 1):
        img_p, q, a = samples[(step - 1) % len(samples)]
        with Image.open(img_p) as im:
            pv = img_proc(images=im.convert("RGB"), return_tensors="pt").pixel_values.to(dev["device"], dtype=dtype)
        text = f"问：{q} 答：{a}"
        ids = tokenizer(text, return_tensors="pt", max_length=64, truncation=True).input_ids.to(dev["device"])
        opt.zero_grad(set_to_none=True)
        out = model(pixel_values=pv, decoder_input_ids=ids, labels=ids)
        loss = out.loss
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
        logger.log(step, {"loss": round(last_loss, 4), "mode": "vlm_smoke"})
        print(f"  step {step:2d}/{steps} | vlm_loss={last_loss:.4f}")

    adapter_dir = output_dir / "final_vlm_adapter"
    model.decoder.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"[完成] 冒烟 VLM 图文微调闭环验证通过，Adapter 已保存: {adapter_dir}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多模态 VLM（Qwen2.5-VL-7B/3B）图文->文本 QLoRA 微调")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct", help="VLM 基座模型（可设为 Qwen/Qwen2.5-VL-7B-Instruct）")
    parser.add_argument("--manifest", default=None, help="图文清单 JSONL（含 image_path/prompt/response）")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "vlm_qlora"), help="输出目录")
    parser.add_argument("--max-pixels", type=int, default=512 * 28 * 28, help="限制最大图像像素，16GB 显存关键防爆参数")
    parser.add_argument("--max-steps", type=int, default=0, help="最大训练步数（0 使用默认步数）")
    parser.add_argument("--lr", type=float, default=1e-4, help="LoRA 学习率")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA 秩 r")
    parser.add_argument("--hf-endpoint", default=None, help="可选 Hugging Face 镜像地址")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟测试：本地 ViT+Qwen2 图文问答闭环")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    common_utils.resolve_hf_endpoint(args.hf_endpoint)
    output_dir = common_utils.ensure_dir(args.output_dir)

    try:
        import torch
        import transformers
        from PIL import Image
        from peft import get_peft_model
        from transformers import AutoProcessor
    except ImportError as exc:
        print(f"[缺少依赖] {exc}，请先安装 --profile llm 依赖。", file=sys.stderr)
        return 1

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()

    samples = load_vlm_manifest(Path(args.manifest)) if (args.manifest and not args.smoke_test) else prepare_synthetic_vlm_samples(output_dir)
    if args.smoke_test:
        return run_smoke_vlm(args, dev, output_dir, samples)

    common_utils.warn_if_windows_drvfs(output_dir, purpose="VLM 输出目录")
    # 兼容新旧 transformers 中的视觉语言自动类名称
    auto_vlm_cls = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(transformers, "AutoModelForVision2Seq")
    dtype = dev["amp_dtype"] if dev["cuda_available"] else torch.float32
    model_kwargs: dict[str, Any] = {"torch_dtype": dtype, "trust_remote_code": True}
    if dev["cuda_available"]:
        model_kwargs["quantization_config"] = lfc.build_bnb_4bit_config(dtype)
        model_kwargs["device_map"] = "auto"

    print(f"[加载 VLM] {args.model_id} (max_pixels={args.max_pixels})")
    processor = AutoProcessor.from_pretrained(
        args.model_id,
        min_pixels=256 * 28 * 28,
        max_pixels=args.max_pixels,
        trust_remote_code=True,
    )
    lfc.set_pad_token_if_missing(processor.tokenizer)
    model = auto_vlm_cls.from_pretrained(args.model_id, **model_kwargs)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model = get_peft_model(model, lfc.build_default_lora_config(args.lora_r, args.lora_r * 2))
    model.print_trainable_parameters()

    try:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    except Exception:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    steps = args.max_steps if args.max_steps > 0 else 30
    logger = common_utils.MetricsLogger(output_dir / "metrics.jsonl")
    try:
        for step in range(1, steps + 1):
            model.train()
            img_p, prompt, resp = samples[(step - 1) % len(samples)]
            with Image.open(img_p) as im:
                rgb_img = im.convert("RGB")
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text", "text": resp}]},
            ]
            prompt_only = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            full_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            prompt_text = processor.apply_chat_template(prompt_only, tokenize=False, add_generation_prompt=True)

            inputs = processor(text=[full_text], images=[rgb_img], padding=True, return_tensors="pt").to(model.device)
            prompt_len = processor(text=[prompt_text], images=[rgb_img], return_tensors="pt").input_ids.shape[1]
            labels = inputs["input_ids"].clone()
            # 仅对模型回答部分计算交叉熵损失，屏蔽用户图文提示部分的梯度
            labels[:, :prompt_len] = -100

            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=labels).loss
            loss.backward()
            optimizer.step()

            if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
                rec = logger.log(step, {"loss": round(float(loss.item()), 4)})
                print(f"  step {step:3d}/{steps} | vlm_loss={loss.item():.4f} | 峰值显存={rec['peak_allocated_mb']} MB")
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice("Qwen2.5-VL 图文 QLoRA"), file=sys.stderr)
        return 2

    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    print(f"[VLM 微调完成] Adapter 已保存至: {adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
