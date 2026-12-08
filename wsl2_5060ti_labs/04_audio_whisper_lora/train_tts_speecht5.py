#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向四（语音专题）：轻量级 TTS 语音合成微调实战（SpeechT5 + HiFi-GAN + PEFT LoRA）。

特点：
  1. 复用 transformers + peft 原生栈，无需复杂 C++ 编译即可在 WSL2 跑通文本->梅尔频谱->声码器波形闭环；
  2. 真实模式支持 microsoft/speecht5_tts 微调指定说话人音色/韵律并导出 16kHz WAV 音频；
  3. --smoke-test 离线构建微型 SpeechT5 + HiFi-GAN 与合成目标梅尔谱，零外网跑通训练与 WAV 生成。
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Any

LABS_ROOT = Path(__file__).resolve().parents[1]
if str(LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(LABS_ROOT))
CURR_DIR = Path(__file__).resolve().parent

import common_utils  # noqa: E402


def align_mel_frames(mel_frames: Any, reduction_factor: int) -> Any:
    """将梅尔频谱帧数对齐到 reduction_factor 的整数倍，避免 SpeechT5 解码器报尺寸错误。"""
    import torch

    t_len = mel_frames.shape[0]
    if reduction_factor <= 1:
        return mel_frames
    usable = (t_len // reduction_factor) * reduction_factor
    if usable == 0:
        pad = reduction_factor - t_len
        return torch.nn.functional.pad(mel_frames, (0, 0, 0, pad))
    return mel_frames[:usable]


def write_wav_pcm16(path: Path, waveform_1d: Any, sr: int = 16000) -> None:
    """使用 soundfile 或标准库 wave 安全写出 16kHz 单声道 WAV 文件。"""
    import numpy as np

    arr = np.asarray(waveform_1d, dtype=np.float32).reshape(-1)
    try:
        import soundfile as sf

        sf.write(str(path), arr, sr)
        return
    except Exception:
        pass

    peak = float(np.max(np.abs(arr))) if arr.size else 1.0
    if peak > 1.0:
        arr = arr / peak
    pcm16 = np.clip(arr * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def simple_ascii_encode(text: str, vocab_size: int = 128, max_len: int = 64) -> list[int]:
    """冒烟测试用轻量 ASCII/UTF-8 字节映射，避开 SentencePiece 外部词表文件依赖。"""
    ids = [max(2, b % (vocab_size - 2)) for b in text.encode("utf-8")[: max_len - 1]]
    ids.append(1)  # EOS
    return ids


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpeechT5 轻量 TTS 语音合成 LoRA 微调")
    parser.add_argument("--model-id", default="microsoft/speecht5_tts", help="TTS 声学模型 ID")
    parser.add_argument("--vocoder-id", default="microsoft/speecht5_hifigan", help="HiFi-GAN 声码器 ID")
    parser.add_argument("--manifest", default=None, help="本地音频清单 JSONL（每行含 audio_path 与 text）")
    parser.add_argument("--speaker-npy", default=None, help="可选 512 维说话人 x-vector (.npy)")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "speecht5_tts"), help="输出目录")
    parser.add_argument("--test-text", default="Welcome to WSL2 RTX 5060 Ti training lab.", help="微调后合成测试文本")
    parser.add_argument("--steps", type=int, default=0, help="训练步数（0 使用默认步数）")
    parser.add_argument("--lr", type=float, default=5e-4, help="LoRA 学习率")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA 秩 r")
    parser.add_argument("--hf-endpoint", default=None, help="可选 Hugging Face 镜像地址")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟测试：本地微型 SpeechT5 + HiFi-GAN 生成 WAV")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args(argv)


def run_smoke_tts(args: argparse.Namespace, dev: dict[str, Any], output_dir: Path) -> int:
    """离线构建微型 SpeechT5 + HiFi-GAN，真实跑通梅尔谱微调与波形生成闭环。"""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import SpeechT5Config, SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5HifiGanConfig

    print("[冒烟模式] 正在本地构建微型 SpeechT5 + HiFi-GAN 声码器（全程离线）...")
    cfg = SpeechT5Config(
        vocab_size=128,
        hidden_size=64,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        num_mel_bins=80,
        reduction_factor=2,
        speaker_embedding_dim=64,
        use_guided_attention_loss=False,
    )
    model = SpeechT5ForTextToSpeech(cfg)
    model.config.use_cache = False
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora_cfg).to(dev["device"])

    vocoder_cfg = SpeechT5HifiGanConfig(
        model_in_dim=80,
        upsample_rates=[4, 4, 4, 2],
        upsample_kernel_sizes=[8, 8, 8, 4],
        upsample_initial_channel=64,
        resblock_kernel_sizes=[3, 5],
        resblock_dilation_sizes=[[1, 3], [1, 3]],
    )
    vocoder = SpeechT5HifiGan(vocoder_cfg).to(dev["device"])
    vocoder.eval()

    input_ids = torch.tensor([simple_ascii_encode(args.test_text)], dtype=torch.long, device=dev["device"])
    # 构造带周期谐波结构的合成目标梅尔频谱 (1, 16, 80)
    t_grid = torch.linspace(0.0, 3.14, 16, device=dev["device"]).unsqueeze(-1)
    mel_bins = torch.linspace(0.0, 1.0, 80, device=dev["device"]).unsqueeze(0)
    target_mel = align_mel_frames((torch.sin(t_grid + mel_bins * 4.0) * 0.5).squeeze(0), cfg.reduction_factor).unsqueeze(0)
    speaker_emb = torch.randn((1, cfg.speaker_embedding_dim), device=dev["device"])
    speaker_emb = torch.nn.functional.normalize(speaker_emb, dim=-1)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    logger = common_utils.MetricsLogger(output_dir / "metrics.jsonl")
    steps = args.steps if args.steps > 0 else 6

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, speaker_embeddings=speaker_emb, labels=target_mel)
        loss = out.loss
        loss.backward()
        opt.step()
        rec = logger.log(step, {"loss": round(float(loss.item()), 4), "mode": "tts_smoke"})
        print(f"  step {step:2d}/{steps} | tts_mel_loss={loss.item():.4f} | 峰值显存={rec['peak_allocated_mb']} MB")

    adapter_dir = output_dir / "final_tts_adapter"
    model.save_pretrained(str(adapter_dir))

    model.eval()
    model.config.use_cache = True
    with torch.no_grad():
        # 使用最小阈值限制最大帧步数，确保随机初始化微型网络也在 1 秒内完成采样
        mel_out = model.generate(input_ids=input_ids, speaker_embeddings=speaker_emb, max_length_ratio=1.0, threshold=0.9)
        if mel_out.ndim == 2:
            mel_out = mel_out.unsqueeze(0)
        wav_tensor = vocoder(mel_out)[0].detach().cpu()

    out_wav = output_dir / "tts_smoke_preview.wav"
    write_wav_pcm16(out_wav, wav_tensor.numpy(), sr=16000)
    print(f"[TTS 冒烟完成] Adapter={adapter_dir} | 合成音频={out_wav} (采样数={wav_tensor.numel()})")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    common_utils.resolve_hf_endpoint(args.hf_endpoint)
    output_dir = common_utils.ensure_dir(args.output_dir)

    try:
        import numpy as np
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor
    except ImportError as exc:
        print(
            f"[缺少依赖] {exc}\n"
            "请先安装音频依赖：bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile aigc",
            file=sys.stderr,
        )
        return 1

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()

    if args.smoke_test:
        return run_smoke_tts(args, dev, output_dir)

    if not args.manifest:
        print("[错误] 真实模式请通过 --manifest 提供包含 audio_path 与 text 的 JSONL 清单，或先加 --smoke-test 试跑。", file=sys.stderr)
        return 1

    manifest_path = Path(args.manifest)
    common_utils.warn_if_windows_drvfs(manifest_path, purpose="TTS 语音训练集")
    sys.path.insert(0, str(CURR_DIR))
    from train_whisper_lora import read_wav_16k  # 复用同一 WAV 读取器避免重复实现

    processor = SpeechT5Processor.from_pretrained(args.model_id)
    model = SpeechT5ForTextToSpeech.from_pretrained(args.model_id)
    model.config.use_cache = False
    vocoder = SpeechT5HifiGan.from_pretrained(args.vocoder_id)

    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora_cfg).to(dev["device"])
    model.print_trainable_parameters()

    if args.speaker_npy and Path(args.speaker_npy).is_file():
        spk_vec = torch.from_numpy(np.load(args.speaker_npy)).float().view(1, -1)
    else:
        spk_vec = torch.nn.functional.normalize(torch.randn((1, model.config.speaker_embedding_dim)), dim=-1)
    spk_vec = spk_vec.to(dev["device"])

    encoded: list[tuple[Any, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        wav, sr = read_wav_16k(Path(item["audio_path"]))
        text_ids = processor(text=str(item["text"]), return_tensors="pt").input_ids
        mel = processor(audio_target=wav, sampling_rate=sr, return_tensors="pt").labels[0]
        mel = align_mel_frames(mel, model.config.reduction_factor).unsqueeze(0)
        encoded.append((text_ids.to(dev["device"]), mel.to(dev["device"])))

    if not encoded:
        print(f"[错误] 清单 {manifest_path} 为空", file=sys.stderr)
        return 1

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    logger = common_utils.MetricsLogger(output_dir / "metrics.jsonl")
    steps = args.steps if args.steps > 0 else 80

    try:
        for step in range(1, steps + 1):
            model.train()
            t_ids, labels_mel = encoded[(step - 1) % len(encoded)]
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=t_ids, speaker_embeddings=spk_vec, labels=labels_mel).loss
            loss.backward()
            opt.step()
            if step == 1 or step % max(1, steps // 8) == 0 or step == steps:
                rec = logger.log(step, {"loss": round(float(loss.item()), 4), "mode": "speecht5"})
                print(f"  step {step:3d}/{steps} | loss={loss.item():.4f} | 峰值显存={rec['peak_allocated_mb']} MB")
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice("SpeechT5 TTS 微调"), file=sys.stderr)
        return 2

    adapter_dir = output_dir / "final_tts_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    model.eval()
    model.config.use_cache = True
    vocoder = vocoder.to(dev["device"]).eval()
    test_ids = processor(text=args.test_text, return_tensors="pt").input_ids.to(dev["device"])
    with torch.no_grad():
        wav_out = model.generate_speech(test_ids, speaker_embeddings=spk_vec, vocoder=vocoder).cpu().numpy()
    out_wav = output_dir / "tts_preview.wav"
    write_wav_pcm16(out_wav, wav_out, sr=16000)
    print(f"[TTS 完成] Adapter={adapter_dir} | 合成试听音频={out_wav}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
