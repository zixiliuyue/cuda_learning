#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向三：Whisper 语音识别 LoRA 微调实战（适配 RTX 5060 Ti 16GB）。

特点：
  1. 真实场景可微调 openai/whisper-small 或 openai/whisper-large-v3-turbo（PEFT LoRA），
     支持本地 WAV+JSONL 列表或 Hugging Face 语音数据集；
  2. 提供 --smoke-test 离线模式：本地构造微型 WhisperConfig + 合成扫频 WAV 语音，
     无需联网或安装 torchaudio/torchcodec，30 秒内跑通 声学梅尔特征 -> Seq2Seq LoRA 训练 -> 自回归转录闭环。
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


def write_synthetic_wav(path: Path, freq_hz: float, duration_sec: float = 1.5, sr: int = 16000) -> None:
    """使用标准库 wave 生成 16kHz 单声道测试音频，避开第三方音频后端兼容问题。"""
    import numpy as np

    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    signal = 0.35 * np.sin(2.0 * np.pi * freq_hz * t)
    pcm16 = np.clip(signal * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def read_wav_16k(path: Path) -> tuple[Any, int]:
    """优先使用 soundfile 读取并重采样到 16kHz；标准 PCM WAV 也可由 wave 兜底读取。"""
    import numpy as np

    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32")
    except Exception:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        # 线性插值重采样至 Whisper 标准 16kHz 采样率，避免强制依赖额外的重采样后端
        new_len = max(1, int(len(audio) * 16000 / sr))
        old_idx = np.linspace(0.0, 1.0, len(audio))
        new_idx = np.linspace(0.0, 1.0, new_len)
        audio = np.interp(new_idx, old_idx, audio).astype(np.float32)
    return audio, 16000


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whisper 语音识别 LoRA 微调实战")
    parser.add_argument("--model-id", default="openai/whisper-small", help="Whisper 基座模型（推荐 small / large-v3-turbo）")
    parser.add_argument("--manifest", default=None, help="本地语音清单 JSONL（每行含 audio_path 与 text）")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "whisper_lora"), help="输出目录")
    parser.add_argument("--steps", type=int, default=0, help="训练步数（0 使用默认步数）")
    parser.add_argument("--lr", type=float, default=1e-3, help="LoRA 学习率")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA 秩 r")
    parser.add_argument("--hf-endpoint", default=None, help="可选 Hugging Face 镜像地址")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟测试：本地生成微型 Whisper 与合成 WAV 音频")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    common_utils.resolve_hf_endpoint(args.hf_endpoint)
    output_dir = common_utils.ensure_dir(args.output_dir)

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (
            WhisperConfig,
            WhisperFeatureExtractor,
            WhisperForConditionalGeneration,
            WhisperTokenizerFast,
        )
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    except ImportError as exc:
        print(
            f"[缺少依赖] {exc}\n"
            "请先安装依赖：bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile all",
            file=sys.stderr,
        )
        return 1

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()
    dtype = dev["amp_dtype"] if dev["cuda_available"] else torch.float32
    print(f"[设备] {dev['gpu_name']} | 精度={dev['amp_dtype_name']} | smoke={args.smoke_test}")

    # 1. 准备语音样本列表
    samples: list[tuple[Path, str]] = []
    if args.manifest and not args.smoke_test:
        manifest_path = Path(args.manifest)
        common_utils.warn_if_windows_drvfs(manifest_path, purpose="语音数据集清单")
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            samples.append((Path(item["audio_path"]), str(item["text"])))
    else:
        audio_dir = common_utils.ensure_dir(output_dir / "synthetic_audio")
        demo_pairs = [
            ("tone_440.wav", 440.0, "cuda kernel launch success"),
            ("tone_660.wav", 660.0, "blackwell tensor core active"),
            ("tone_880.wav", 880.0, "whisper lora training complete"),
        ]
        for fname, freq, text in demo_pairs:
            wav_path = audio_dir / fname
            write_synthetic_wav(wav_path, freq)
            samples.append((wav_path, text))

    # 2. 构建模型、特征提取器与分词器
    if args.smoke_test:
        print("[冒烟模式] 正在构建本地微型 Whisper 模型与特征提取器（全程离线）...")
        feature_extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=16000, n_fft=400, hop_length=160, chunk_length=30)
        tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        trainer = trainers.BpeTrainer(
            vocab_size=256,
            min_frequency=1,
            special_tokens=["<|pad|>", "<|startoftranscript|>", "<|endoftext|>", "<|unk|>"],
        )
        tok.train_from_iterator([t for _, t in samples], trainer=trainer)
        tok_path = output_dir / "smoke_whisper_tok.json"
        tok.save(str(tok_path))
        tokenizer = WhisperTokenizerFast(
            tokenizer_file=str(tok_path),
            bos_token="<|startoftranscript|>",
            eos_token="<|endoftext|>",
            unk_token="<|unk|>",
            pad_token="<|pad|>",
        )
        cfg = WhisperConfig(
            vocab_size=len(tokenizer),
            num_mel_bins=80,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=128,
            decoder_ffn_dim=128,
            max_source_positions=1500,
            max_target_positions=64,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            decoder_start_token_id=tokenizer.bos_token_id,
            suppress_tokens=[],
            begin_suppress_tokens=[],
        )
        model = WhisperForConditionalGeneration(cfg)
    else:
        from transformers import WhisperProcessor

        print(f"[加载] Whisper 模型: {args.model_id}")
        processor = WhisperProcessor.from_pretrained(args.model_id)
        feature_extractor = processor.feature_extractor
        tokenizer = processor.tokenizer
        model = WhisperForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora_cfg).to(dev["device"], dtype=dtype)
    model.print_trainable_parameters()

    # 3. 预提取全部语音的 Log-Mel 特征
    encoded_items = []
    for wav_path, transcript in samples:
        audio, sr = read_wav_16k(wav_path)
        feats = feature_extractor(audio, sampling_rate=sr, return_tensors="pt").input_features[0]
        label_ids = tokenizer(transcript).input_ids + [tokenizer.eos_token_id]
        encoded_items.append((feats, torch.tensor(label_ids, dtype=torch.long)))

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    logger = common_utils.MetricsLogger(output_dir / "metrics.jsonl")
    total_steps = args.steps if args.steps > 0 else (8 if args.smoke_test else 60)

    try:
        for step in range(1, total_steps + 1):
            model.train()
            feats, labels = encoded_items[(step - 1) % len(encoded_items)]
            input_features = feats.unsqueeze(0).to(dev["device"], dtype=dtype)
            labels_t = labels.unsqueeze(0).to(dev["device"])

            optimizer.zero_grad(set_to_none=True)
            outputs = model(input_features=input_features, labels=labels_t)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            if step == 1 or step % max(1, total_steps // 5) == 0 or step == total_steps:
                rec = logger.log(step, {"loss": round(float(loss.item()), 4)})
                print(f"  step {step:3d}/{total_steps} | loss={loss.item():.4f} | peak_vram={rec['peak_allocated_mb']} MB")
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice("Whisper LoRA 微调"), file=sys.stderr)
        return 2

    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # 4. 用微调后的模型执行自回归转录验证
    model.eval()
    test_feats = encoded_items[0][0].unsqueeze(0).to(dev["device"], dtype=dtype)
    with torch.no_grad():
        pred_ids = model.generate(input_features=test_feats, max_new_tokens=24)
    decoded = tokenizer.decode(pred_ids[0], skip_special_tokens=True)
    vram = common_utils.get_vram_stats_mb()
    print(f"[完成] 显存峰值={vram['peak_allocated_mb']} MB | 转录验证输出='{decoded}' | Adapter={adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
