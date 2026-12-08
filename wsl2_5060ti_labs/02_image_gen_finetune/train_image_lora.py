#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向二（图片生成微调专题）：16GB 显存扩散模型 LoRA / DreamBooth 训练脚本。

支持四种模式：
  - --mode smoke : 全离线微型 UNet 闭环，20 秒验证去噪训练、定时预览与 LoRA 保存；
  - --mode sd15  : Stable Diffusion 1.5 轻量档（~4-5GB 显存，几分钟出图，免门控）；
  - --mode sdxl  : Stable Diffusion XL（两阶段缓存 VAE/双 CLIP + 8-bit AdamW，~7-9GB）；
  - --mode flux  : FLUX.1（默认免协议 schnell 或 --flux-variant dev，4-bit NF4 + 512px）。

新增工程能力：
  - --sample-every N：训练期间每隔 N 步复用已缓存文本特征采样并经临时 VAE 解码保存预览图；
  - 修复 FLUX.1 _unpack_latents 传入像素尺寸（h * vae_scale_factor）的维度对齐逻辑。
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

LABS_ROOT = Path(__file__).resolve().parents[1]
if str(LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(LABS_ROOT))
CURR_DIR = Path(__file__).resolve().parent

import common_utils  # noqa: E402


def prepare_demo_image_dataset(dataset_dir: Path, size: int = 512, count: int = 6) -> Path:
    """当用户尚未准备个人图库时，自动生成带文本标注的几何风格训练样图。"""
    from PIL import Image, ImageDraw

    dataset_dir.mkdir(parents=True, exist_ok=True)
    palettes = [
        ("cream_red_circle", (245, 240, 228), (195, 55, 45), "circle", "sks_geom minimalist geometric red circle on warm cream paper, clean vector art"),
        ("navy_gold_square", (20, 32, 56), (225, 180, 65), "square", "sks_geom minimalist geometric gold square on deep navy background, clean vector art"),
        ("sage_black_triangle", (215, 228, 214), (35, 38, 42), "triangle", "sks_geom minimalist geometric black triangle on sage paper, clean vector art"),
        ("amber_teal_ring", (245, 215, 165), (25, 125, 125), "circle", "sks_geom minimalist geometric teal circle on warm amber background, clean vector art"),
        ("slate_coral_box", (46, 54, 68), (236, 102, 82), "square", "sks_geom minimalist geometric coral square on slate backdrop, clean vector art"),
        ("ivory_indigo_tri", (248, 245, 238), (52, 72, 168), "triangle", "sks_geom minimalist geometric indigo triangle on ivory paper, clean vector art"),
    ]
    for idx in range(count):
        stem, bg, fg, shape, caption = palettes[idx % len(palettes)]
        img = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(img)
        pad = size // 4
        if shape == "circle":
            draw.ellipse((pad, pad, size - pad, size - pad), fill=fg)
        elif shape == "square":
            draw.rectangle((pad, pad, size - pad, size - pad), fill=fg)
        else:
            draw.polygon([(size // 2, pad), (pad, size - pad), (size - pad, size - pad)], fill=fg)

        img_path = dataset_dir / f"{idx:02d}_{stem}.png"
        txt_path = dataset_dir / f"{idx:02d}_{stem}.txt"
        img.save(img_path)
        txt_path.write_text(caption, encoding="utf-8")
    return dataset_dir


def load_image_caption_pairs(image_dir: Path, resolution: int, fallback_prompt: str) -> list[tuple[Any, str]]:
    """读取目录中的图片与同名 .txt 描述文件，并预处理为 [-1, 1] CHW 张量。"""
    import numpy as np
    import torch
    from PIL import Image

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not files:
        raise ValueError(f"图片目录 {image_dir} 中未找到 .png/.jpg/.webp 文件")

    pairs: list[tuple[torch.Tensor, str]] = []
    for img_path in files:
        with Image.open(img_path) as im:
            im = im.convert("RGB").resize((resolution, resolution), Image.Resampling.BICUBIC)
            arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        txt_path = img_path.with_suffix(".txt")
        caption = txt_path.read_text(encoding="utf-8").strip() if txt_path.is_file() else fallback_prompt
        pairs.append((tensor, caption or fallback_prompt))
    return pairs


def create_optimizer(params, lr: float, use_8bit: bool):
    """优先使用 8-bit AdamW 节省一半优化器状态显存，不可用时回退标准 AdamW。"""
    import torch

    if use_8bit:
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=1e-2), "AdamW8bit"
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=1e-2), "AdamW"


def _save_preview_from_latent(latent_tensor: Any, vae: Any, out_path: Path, device: str, is_flux: bool = False) -> None:
    """将潜变量通过临时挂载的 VAE 解码并保存预览 PNG，随后将 VAE 迁回 CPU 释放显存。"""
    import torch
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if vae is None:
        rgb = latent_tensor[0, :3].float().cpu().clamp(-2.0, 2.0)
        rgb = ((rgb + 2.0) / 4.0 * 255.0).byte().permute(1, 2, 0).numpy()
        Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST).save(out_path)
        return

    vae_dtype = next(vae.parameters()).dtype
    vae.to(device)
    with torch.no_grad():
        lat = latent_tensor.to(device=device, dtype=vae_dtype)
        if is_flux:
            lat = (lat / vae.config.scaling_factor) + vae.config.shift_factor
        else:
            lat = lat / vae.config.scaling_factor
        decoded = vae.decode(lat).sample
    vae.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    img = ((decoded[0].float().cpu().clamp(-1.0, 1.0) + 1.0) / 2.0 * 255.0).byte().permute(1, 2, 0).numpy()
    Image.fromarray(img).save(out_path)


def _sample_unet_preview(
    unet: Any,
    scheduler_cls: Any,
    scheduler_cfg: Any,
    vae: Any,
    sample_shape: tuple[int, ...],
    prompt_embeds: Any,
    added_cond: dict[str, Any] | None,
    device: str,
    dtype: Any,
    seed: int,
    out_path: Path,
) -> None:
    """复用训练中已缓存的文本条件执行 12 步快速去噪，直观查看中间学习进度。"""
    import torch

    unet.eval()
    sched = scheduler_cls.from_config(scheduler_cfg)
    sched.set_timesteps(12, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn(sample_shape, generator=gen).to(device=device, dtype=dtype)
    with torch.no_grad():
        for t in sched.timesteps:
            kwargs: dict[str, Any] = {"encoder_hidden_states": prompt_embeds, "return_dict": False}
            if added_cond is not None:
                kwargs["added_cond_kwargs"] = added_cond
            pred = unet(latent, t, **kwargs)[0]
            latent = sched.step(pred, t, latent, return_dict=False)[0]
    _save_preview_from_latent(latent, vae, out_path, device=device, is_flux=False)
    unet.train()


def run_smoke_diffusion(args: argparse.Namespace, dev: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """完全离线运行微型 UNet + DDPMScheduler + PEFT LoRA 训练闭环。"""
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model

    print("[冒烟模式] 正在本地构建微型 UNet2DConditionModel + PEFT LoRA（无需外网下载权重）...")
    unet = UNet2DConditionModel(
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
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_cfg).to(dev["device"], dtype=dev["amp_dtype"] if dev["cuda_available"] else torch.float32)
    scheduler = DDPMScheduler(num_train_timesteps=100)

    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    optimizer, optim_name = create_optimizer(trainable_params, args.lr, use_8bit=False)
    logger = common_utils.MetricsLogger(output_dir / "metrics.jsonl")

    steps = args.max_steps if args.max_steps > 0 else 6
    sample_every = args.sample_every if args.sample_every > 0 else 3
    dtype = dev["amp_dtype"] if dev["cuda_available"] else torch.float32
    fixed_cond = torch.randn((1, 8, 32), device=dev["device"], dtype=dtype)
    last_loss = 0.0

    for step in range(1, steps + 1):
        latents = torch.randn((2, 4, 16, 16), device=dev["device"], dtype=dtype)
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (2,), device=dev["device"]).long()
        noisy = scheduler.add_noise(latents, noise, timesteps)
        encoder_hidden = torch.randn((2, 8, 32), device=dev["device"], dtype=dtype)

        optimizer.zero_grad(set_to_none=True)
        pred = unet(noisy, timesteps, encoder_hidden_states=encoder_hidden, return_dict=False)[0]
        loss = F.mse_loss(pred.float(), noise.float())
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
        logger.log(step, {"loss": round(last_loss, 5), "mode": "smoke"})
        print(f"  step {step:3d}/{steps} | mse_loss={last_loss:.5f}")

        if sample_every > 0 and step % sample_every == 0:
            _sample_unet_preview(
                unet,
                DDPMScheduler,
                scheduler.config,
                vae=None,
                sample_shape=(1, 4, 16, 16),
                prompt_embeds=fixed_cond,
                added_cond=None,
                device=dev["device"],
                dtype=dtype,
                seed=args.seed,
                out_path=output_dir / "samples" / f"step_{step:04d}.png",
            )

    lora_dir = output_dir / "lora_weights"
    unet.save_pretrained(str(lora_dir))
    return {
        "mode": "smoke",
        "optimizer": optim_name,
        "steps": steps,
        "final_loss": last_loss,
        "lora_dir": str(lora_dir),
    }


def run_unet_cached_lora(
    mode: str,
    args: argparse.Namespace,
    dev: dict[str, Any],
    output_dir: Path,
    pairs: list[tuple[Any, str]],
) -> dict[str, Any]:
    """统一执行 SD1.5 与 SDXL 的两阶段缓存 LoRA 训练（编码缓存卸载 + UNet 单独训练 + 定时出图）。"""
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, StableDiffusionPipeline, StableDiffusionXLPipeline, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

    is_xl = mode == "sdxl"
    default_id = "stabilityai/stable-diffusion-xl-base-1.0" if is_xl else "stable-diffusion-v1-5/stable-diffusion-v1-5"
    model_id = args.model_id or default_id
    pipe_cls = StableDiffusionXLPipeline if is_xl else StableDiffusionPipeline
    dtype = dev["amp_dtype"] if dev["cuda_available"] else torch.float32
    device = dev["device"]

    print(f"[{mode.upper()} 阶段 1/2] 预编码 VAE 潜变量与文本特征，随后卸载编码器释放显存: {model_id}")
    pipe = pipe_cls.from_pretrained(model_id, torch_dtype=dtype)
    vae = pipe.vae
    vae.to(device, dtype=torch.float32 if is_xl else dtype)
    pipe.text_encoder.to(device)
    if is_xl:
        pipe.text_encoder_2.to(device)

    cached_samples: list[dict[str, Any]] = []
    add_time_ids = (
        torch.tensor([args.resolution, args.resolution, 0, 0, args.resolution, args.resolution], dtype=dtype)
        if is_xl
        else None
    )
    with torch.no_grad():
        for img_tensor, caption in pairs:
            pixel_dtype = torch.float32 if is_xl else dtype
            pixel = img_tensor.unsqueeze(0).to(device=device, dtype=pixel_dtype)
            latent = vae.encode(pixel).latent_dist.sample() * vae.config.scaling_factor
            if is_xl:
                prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(
                    prompt=caption,
                    device=device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                )
                cached_samples.append(
                    {
                        "latent": latent.squeeze(0).to(device="cpu", dtype=dtype),
                        "prompt_embeds": prompt_embeds.squeeze(0).to(device="cpu", dtype=dtype),
                        "pooled_embeds": pooled_embeds.squeeze(0).to(device="cpu", dtype=dtype),
                    }
                )
            else:
                prompt_embeds, _ = pipe.encode_prompt(
                    prompt=caption,
                    device=device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                )
                cached_samples.append(
                    {
                        "latent": latent.squeeze(0).to(device="cpu", dtype=dtype),
                        "prompt_embeds": prompt_embeds.squeeze(0).to(device="cpu", dtype=dtype),
                    }
                )

    # 仅保留 VAE 于 CPU 内存以供 --sample-every 定时解码预览图，CLIP 等文本编码器全部释放
    vae.to("cpu")
    keep_vae = vae if args.sample_every > 0 else None
    del pipe
    if args.sample_every <= 0:
        del vae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[{mode.upper()} 阶段 2/2] 单载 UNet + 注入 LoRA + 8-bit AdamW 训练...")
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype)
    unet.enable_gradient_checkpointing()
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_cfg).to(device)
    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    optimizer, optim_name = create_optimizer(trainable_params, args.lr, use_8bit=dev["cuda_available"])
    logger = common_utils.MetricsLogger(output_dir / "metrics.jsonl")

    steps = args.max_steps if args.max_steps > 0 else 200
    last_loss = 0.0
    sample_latent_shape = (1,) + tuple(cached_samples[0]["latent"].shape)

    for step in range(1, steps + 1):
        unet.train()
        sample = cached_samples[(step - 1) % len(cached_samples)]
        latents = sample["latent"].unsqueeze(0).to(device)
        prompt_embeds = sample["prompt_embeds"].unsqueeze(0).to(device)

        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device).long()
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

        unet_kwargs: dict[str, Any] = {"encoder_hidden_states": prompt_embeds, "return_dict": False}
        if is_xl and add_time_ids is not None:
            unet_kwargs["added_cond_kwargs"] = {
                "text_embeds": sample["pooled_embeds"].unsqueeze(0).to(device),
                "time_ids": add_time_ids.unsqueeze(0).to(device),
            }
        pred = unet(noisy_latents, timesteps, **unet_kwargs)[0]
        loss = F.mse_loss(pred.float(), noise.float()) / args.grad_accum
        loss.backward()
        last_loss = float(loss.item() * args.grad_accum)

        if step % args.grad_accum == 0 or step == steps:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            rec = logger.log(step, {"loss": round(last_loss, 5), "mode": mode})
            print(f"  step {step:4d}/{steps} | loss={last_loss:.5f} | peak_vram={rec['peak_allocated_mb']} MB")

        if args.sample_every > 0 and step % args.sample_every == 0:
            preview_cond = None
            if is_xl and add_time_ids is not None:
                preview_cond = {
                    "text_embeds": cached_samples[0]["pooled_embeds"].unsqueeze(0).to(device),
                    "time_ids": add_time_ids.unsqueeze(0).to(device),
                }
            preview_path = output_dir / "samples" / f"step_{step:04d}.png"
            _sample_unet_preview(
                unet,
                DDPMScheduler,
                noise_scheduler.config,
                vae=keep_vae,
                sample_shape=sample_latent_shape,
                prompt_embeds=cached_samples[0]["prompt_embeds"].unsqueeze(0).to(device),
                added_cond=preview_cond,
                device=device,
                dtype=dtype,
                seed=args.seed,
                out_path=preview_path,
            )
            print(f"  [过程预览] 已输出 step {step} 预览图 -> {preview_path}")

    lora_dir = output_dir / "lora_weights"
    lora_dir.mkdir(parents=True, exist_ok=True)
    pipe_cls.save_lora_weights(
        save_directory=str(lora_dir),
        unet_lora_layers=get_peft_model_state_dict(unet),
    )
    return {
        "mode": mode,
        "model_id": model_id,
        "optimizer": optim_name,
        "steps": steps,
        "final_loss": last_loss,
        "lora_dir": str(lora_dir),
    }


def run_flux_lora(args: argparse.Namespace, dev: dict[str, Any], output_dir: Path, pairs: list[tuple[Any, str]]) -> dict[str, Any]:
    """16GB 显存极限优化版 FLUX.1 LoRA 训练：编码缓存卸载 + 4-bit NF4 Transformer + 8-bit AdamW。"""
    import torch
    import torch.nn.functional as F
    from diffusers import BitsAndBytesConfig as DiffusersBNBConfig
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

    default_flux = "black-forest-labs/FLUX.1-schnell" if args.flux_variant == "schnell" else "black-forest-labs/FLUX.1-dev"
    model_id = args.model_id or default_flux
    dtype = dev["amp_dtype"] if dev["cuda_available"] else torch.float32
    device = dev["device"]

    print(f"[FLUX 阶段 1/2] 预编码 VAE 潜变量与 CLIP/T5 文本向量（512~768px 适配 16GB）: {model_id}")
    try:
        pipe = FluxPipeline.from_pretrained(model_id, transformer=None, torch_dtype=dtype)
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg or "gated" in msg.lower():
            raise RuntimeError(
                f"访问 {model_id} 需要 Hugging Face 门控授权（401/403）。\n"
                "  解决办法：1) 先在网页同意协议并运行 `hf auth login`；"
                "2) 或改用免协议版本 `--flux-variant schnell`。"
            ) from exc
        raise

    vae = pipe.vae
    vae.to(device)
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)

    cached_samples: list[dict[str, Any]] = []
    with torch.no_grad():
        for img_tensor, caption in pairs:
            pixel = img_tensor.unsqueeze(0).to(device=device, dtype=dtype)
            latents = vae.encode(pixel).latent_dist.sample()
            latents = (latents - vae.config.shift_factor) * vae.config.scaling_factor
            prompt_embeds, pooled_embeds, text_ids = pipe.encode_prompt(
                prompt=caption,
                prompt_2=caption,
                device=device,
                max_sequence_length=256,
            )
            cached_samples.append(
                {
                    "latent": latents.squeeze(0).to(device="cpu", dtype=dtype),
                    "prompt_embeds": prompt_embeds.squeeze(0).to(device="cpu", dtype=dtype),
                    "pooled_embeds": pooled_embeds.squeeze(0).to(device="cpu", dtype=dtype),
                    "text_ids": text_ids.to(device="cpu", dtype=dtype),
                }
            )

    vae.to("cpu")
    keep_vae = vae if args.sample_every > 0 else None
    del pipe
    if args.sample_every <= 0:
        del vae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[FLUX 阶段 2/2] 以 4-bit NF4 加载 FluxTransformer2DModel 并注入 LoRA...")
    bnb_cfg = DiffusersBNBConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    transformer = FluxTransformer2DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        quantization_config=bnb_cfg,
        torch_dtype=dtype,
    )
    transformer.enable_gradient_checkpointing()
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    transformer = get_peft_model(transformer, lora_cfg)
    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer, optim_name = create_optimizer(trainable_params, args.lr, use_8bit=dev["cuda_available"])
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
    logger = common_utils.MetricsLogger(output_dir / "metrics.jsonl")

    steps = args.max_steps if args.max_steps > 0 else 200
    last_loss = 0.0
    for step in range(1, steps + 1):
        transformer.train()
        sample = cached_samples[(step - 1) % len(cached_samples)]
        latents = sample["latent"].unsqueeze(0).to(device)
        prompt_embeds = sample["prompt_embeds"].unsqueeze(0).to(device)
        pooled_embeds = sample["pooled_embeds"].unsqueeze(0).to(device)
        text_ids = sample["text_ids"].to(device)

        bsz, c, h, w = latents.shape
        noise = torch.randn_like(latents)
        u = torch.sigmoid(torch.randn((bsz,), device=device, dtype=torch.float32))
        indices = (u * scheduler.config.num_train_timesteps).long().clamp(0, scheduler.config.num_train_timesteps - 1)
        timesteps = scheduler.timesteps[indices].to(device=device)
        sigmas = u.view(bsz, 1, 1, 1).to(dtype=dtype)

        noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
        packed_noisy = FluxPipeline._pack_latents(noisy_latents, bsz, c, h, w)
        img_ids = FluxPipeline._prepare_latent_image_ids(bsz, h // 2, w // 2, device, dtype)
        guidance = torch.full((bsz,), 3.5, device=device, dtype=dtype) if transformer.config.guidance_embeds else None

        pred = transformer(
            hidden_states=packed_noisy,
            timestep=timesteps / 1000.0,
            guidance=guidance,
            pooled_projections=pooled_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]
        # _unpack_latents 需要原图像素宽高 (h * vae_scale_factor)，此处 VAE 8x 压缩与 2x pack 已在方法内部拆算
        pred = FluxPipeline._unpack_latents(pred, h * vae_scale_factor, w * vae_scale_factor, vae_scale_factor)
        target = noise - latents
        loss = F.mse_loss(pred.float(), target.float()) / args.grad_accum
        loss.backward()
        last_loss = float(loss.item() * args.grad_accum)

        if step % args.grad_accum == 0 or step == steps:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            rec = logger.log(step, {"loss": round(last_loss, 5), "mode": "flux"})
            print(f"  step {step:4d}/{steps} | flow_loss={last_loss:.5f} | peak_vram={rec['peak_allocated_mb']} MB")

        if args.sample_every > 0 and step % args.sample_every == 0 and keep_vae is not None:
            transformer.eval()
            gen = torch.Generator(device="cpu").manual_seed(args.seed)
            z = torch.randn((1, c, h, w), generator=gen).to(device=device, dtype=dtype)
            eval_sched = FlowMatchEulerDiscreteScheduler.from_config(scheduler.config)
            eval_sched.set_timesteps(4 if args.flux_variant == "schnell" else 12, device=device)
            z_packed = FluxPipeline._pack_latents(z, 1, c, h, w)
            with torch.no_grad():
                for t in eval_sched.timesteps:
                    t_batch = torch.full((1,), t, device=device, dtype=dtype) / 1000.0
                    vel = transformer(
                        hidden_states=z_packed,
                        timestep=t_batch,
                        guidance=guidance,
                        pooled_projections=cached_samples[0]["pooled_embeds"].unsqueeze(0).to(device),
                        encoder_hidden_states=cached_samples[0]["prompt_embeds"].unsqueeze(0).to(device),
                        txt_ids=cached_samples[0]["text_ids"].to(device),
                        img_ids=img_ids,
                        return_dict=False,
                    )[0]
                    z_packed = eval_sched.step(vel, t, z_packed, return_dict=False)[0]
            z_unpacked = FluxPipeline._unpack_latents(z_packed, h * vae_scale_factor, w * vae_scale_factor, vae_scale_factor)
            preview_path = output_dir / "samples" / f"step_{step:04d}.png"
            _save_preview_from_latent(z_unpacked, keep_vae, preview_path, device=device, is_flux=True)
            print(f"  [过程预览] 已输出 step {step} FLUX 预览图 -> {preview_path}")

    lora_dir = output_dir / "lora_weights"
    lora_dir.mkdir(parents=True, exist_ok=True)
    FluxPipeline.save_lora_weights(
        save_directory=str(lora_dir),
        transformer_lora_layers=get_peft_model_state_dict(transformer),
    )
    return {
        "mode": "flux",
        "model_id": model_id,
        "optimizer": optim_name,
        "steps": steps,
        "final_loss": last_loss,
        "lora_dir": str(lora_dir),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="16GB 显存图片生成 LoRA / DreamBooth 微调（smoke / sd15 / sdxl / flux）")
    parser.add_argument("--mode", choices=["smoke", "sd15", "sdxl", "flux"], default="smoke", help="训练模式")
    parser.add_argument("--flux-variant", choices=["schnell", "dev"], default="schnell", help="FLUX 默认子型号（schnell 免登录授权）")
    parser.add_argument("--model-id", default=None, help="自定义基座模型 ID 或本地路径")
    parser.add_argument("--image-dir", default=None, help="本地图片+txt 标注目录（不填则自动生成几何风格样例）")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "image_lora"), help="输出目录")
    parser.add_argument("--resolution", type=int, default=512, help="训练分辨率（SD1.5/FLUX 建议 512，SDXL 可用 512~1024）")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA 秩 r")
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率")
    parser.add_argument("--grad-accum", type=int, default=4, help="梯度累积步数")
    parser.add_argument("--max-steps", type=int, default=0, help="最大训练步数（0 使用各模式默认步数）")
    parser.add_argument("--sample-every", type=int, default=0, help="每隔 N 步自动采样保存一张训练中预览图（0 关闭）")
    parser.add_argument("--instance-prompt", "--fallback-prompt", dest="fallback_prompt", default="sks_geom minimalist geometric vector art", help="DreamBooth 主体触发词提示词（无同名 txt 时生效）")
    parser.add_argument("--hf-endpoint", default=None, help="可选 Hugging Face 镜像地址")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    common_utils.resolve_hf_endpoint(args.hf_endpoint)
    output_dir = common_utils.ensure_dir(args.output_dir)

    try:
        import torch
        import diffusers  # noqa: F401
        import peft  # noqa: F401
    except ImportError as exc:
        print(
            f"[缺少依赖] {exc}\n"
            "请先安装 AIGC 依赖：bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile aigc",
            file=sys.stderr,
        )
        return 1

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()
    print(f"[设备] {dev['gpu_name']} | CUDA={dev['cuda_version']} | 模式={args.mode} | 精度={dev['amp_dtype_name']}")

    try:
        if args.mode == "smoke":
            summary = run_smoke_diffusion(args, dev, output_dir)
        else:
            img_dir = Path(args.image_dir) if args.image_dir else prepare_demo_image_dataset(output_dir / "demo_dataset", size=args.resolution)
            common_utils.warn_if_windows_drvfs(img_dir, purpose="图像训练数据集")
            pairs = load_image_caption_pairs(img_dir, args.resolution, args.fallback_prompt)
            print(f"[数据] 已准备训练样本 {len(pairs)} 张（分辨率={args.resolution}x{args.resolution}）")
            if args.mode in ("sd15", "sdxl"):
                summary = run_unet_cached_lora(args.mode, args, dev, output_dir, pairs)
            else:
                summary = run_flux_lora(args, dev, output_dir, pairs)
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice(f"Diffusion LoRA ({args.mode})"), file=sys.stderr)
        return 2

    vram = common_utils.get_vram_stats_mb()
    meta = {**summary, **vram, "resolution": args.resolution}
    (output_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 显存峰值={meta['peak_allocated_mb']} MB | LoRA 已保存至: {meta['lora_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
