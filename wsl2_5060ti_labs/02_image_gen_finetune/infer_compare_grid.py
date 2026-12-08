#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向二（图片生成微调专题）：同种子「微调前基座 vs 加载 LoRA 后」对比生图脚本。

功能：
  1. 自动读取 train_image_lora.py 生成的 run_meta.json；
  2. 使用完全相同的随机种子（Generator）分别生成未挂载 LoRA 与挂载 LoRA 的结果图；
  3. 通过 Pillow 拼接成带顶部标签栏的左右对比图（compare_grid.png），方便周末直观验收微调风格迁移效果。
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

import common_utils  # noqa: E402


def compose_side_by_side_grid(
    left_img: Any,
    right_img: Any,
    left_label: str = "Base (Before LoRA)",
    right_label: str = "Finetuned (With LoRA)",
) -> Any:
    """将两张同尺寸结果图拼成带白底顶栏标注的左右对比图。"""
    from PIL import Image, ImageDraw

    w, h = left_img.size
    right_resized = right_img.resize((w, h), Image.Resampling.BICUBIC) if right_img.size != (w, h) else right_img
    header_h = 36
    gap = 12
    canvas = Image.new("RGB", (w * 2 + gap, h + header_h), (248, 248, 248))
    canvas.paste(left_img.convert("RGB"), (0, header_h))
    canvas.paste(right_resized.convert("RGB"), (w + gap, header_h))

    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), left_label, fill=(40, 40, 40))
    draw.text((w + gap + 10, 10), right_label, fill=(15, 118, 84))
    return canvas


def _denoise_smoke_latent(unet, scheduler, init_latent, cond, steps: int, device: str):
    """在冒烟模式下执行完整多步去噪，并把前 3 通道映射为可视化 RGB 图。"""
    import torch
    from PIL import Image

    scheduler.set_timesteps(min(steps, 10), device=device)
    sample = init_latent.clone()
    with torch.no_grad():
        for t in scheduler.timesteps:
            noise_pred = unet(sample, t, encoder_hidden_states=cond, return_dict=False)[0]
            sample = scheduler.step(noise_pred, t, sample, return_dict=False)[0]
    rgb = sample[0, :3].float().cpu().clamp(-2.0, 2.0)
    rgb = ((rgb + 2.0) / 4.0 * 255.0).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_dir = CURR_DIR / "outputs" / "image_lora"
    parser = argparse.ArgumentParser(description="同种子对比生成：微调前基座 vs LoRA 微调后")
    parser.add_argument("--run-dir", default=str(default_dir), help="train_image_lora.py 输出目录")
    parser.add_argument("--prompt", default="sks_geom minimalist geometric red circle on warm cream paper, clean vector art", help="测试提示词")
    parser.add_argument("--steps", type=int, default=20, help="采样步数")
    parser.add_argument("--out-image", default=None, help="对比网格 PNG 输出路径")
    parser.add_argument("--hf-endpoint", default=None, help="可选 Hugging Face 镜像地址")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子（确保对比公平）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    common_utils.resolve_hf_endpoint(args.hf_endpoint)
    run_dir = Path(args.run_dir)
    meta_file = run_dir / "run_meta.json"
    if not meta_file.is_file():
        print(f"[错误] 未找到 {meta_file}，请先运行 train_image_lora.py", file=sys.stderr)
        return 1

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    mode = meta.get("mode", "smoke")
    lora_dir = meta["lora_dir"]
    out_image = Path(args.out_image) if args.out_image else (run_dir / f"compare_grid_{mode}.png")

    try:
        import torch
    except ImportError as exc:
        print(f"[缺少依赖] {exc}", file=sys.stderr)
        return 1

    dev = common_utils.configure_blackwell_torch()
    dtype = dev["amp_dtype"] if dev["cuda_available"] else torch.float32

    if mode == "smoke":
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from peft import PeftModel

        base_unet = UNet2DConditionModel(
            sample_size=16,
            in_channels=4,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(32, 64),
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=32,
            attention_head_dim=8,
        )
        peft_unet = PeftModel.from_pretrained(base_unet, lora_dir).to(dev["device"], dtype=dtype)
        peft_unet.eval()
        scheduler = DDPMScheduler(num_train_timesteps=100)

        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        init_latent = torch.randn((1, 4, 16, 16), generator=gen).to(dev["device"], dtype=dtype)
        cond = torch.randn((1, 8, 32), generator=gen).to(dev["device"], dtype=dtype)

        with peft_unet.disable_adapter():
            before_img = _denoise_smoke_latent(peft_unet, scheduler, init_latent, cond, args.steps, dev["device"])
        after_img = _denoise_smoke_latent(peft_unet, scheduler, init_latent, cond, args.steps, dev["device"])
    elif mode == "sd15":
        from diffusers import StableDiffusionPipeline

        pipe = StableDiffusionPipeline.from_pretrained(meta["model_id"], torch_dtype=dtype).to(dev["device"])
        res = meta.get("resolution", 512)
        before_img = pipe(
            args.prompt,
            num_inference_steps=args.steps,
            height=res,
            width=res,
            generator=torch.Generator(device=dev["device"]).manual_seed(args.seed),
        ).images[0]
        pipe.load_lora_weights(lora_dir)
        after_img = pipe(
            args.prompt,
            num_inference_steps=args.steps,
            height=res,
            width=res,
            generator=torch.Generator(device=dev["device"]).manual_seed(args.seed),
        ).images[0]
    elif mode == "sdxl":
        from diffusers import StableDiffusionXLPipeline

        pipe = StableDiffusionXLPipeline.from_pretrained(meta["model_id"], torch_dtype=dtype).to(dev["device"])
        res = meta.get("resolution", 512)
        before_img = pipe(
            args.prompt,
            num_inference_steps=args.steps,
            height=res,
            width=res,
            generator=torch.Generator(device=dev["device"]).manual_seed(args.seed),
        ).images[0]
        pipe.load_lora_weights(lora_dir)
        after_img = pipe(
            args.prompt,
            num_inference_steps=args.steps,
            height=res,
            width=res,
            generator=torch.Generator(device=dev["device"]).manual_seed(args.seed),
        ).images[0]
    elif mode == "flux":
        from diffusers import FluxPipeline

        pipe = FluxPipeline.from_pretrained(meta["model_id"], torch_dtype=dtype)
        pipe.enable_model_cpu_offload()
        res = meta.get("resolution", 512)
        before_img = pipe(
            args.prompt,
            num_inference_steps=args.steps,
            height=res,
            width=res,
            guidance_scale=3.5,
            generator=torch.Generator(device="cpu").manual_seed(args.seed),
        ).images[0]
        pipe.load_lora_weights(lora_dir)
        after_img = pipe(
            args.prompt,
            num_inference_steps=args.steps,
            height=res,
            width=res,
            guidance_scale=3.5,
            generator=torch.Generator(device="cpu").manual_seed(args.seed),
        ).images[0]
    else:
        print(f"[错误] 未知模式: {mode}", file=sys.stderr)
        return 1

    grid = compose_side_by_side_grid(before_img, after_img)
    grid.save(out_image)
    print(f"[对比出图完成] 已保存左右对比网格 ({mode}): {out_image}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
