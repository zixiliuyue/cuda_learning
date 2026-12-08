# 专题四：语音识别（Whisper LoRA）与语音合成（TTS 微调）

> **定位**：补全语音方向的「听懂（ASR）」与「开口说（TTS）」双链路实战。在 RTX 5060 Ti 16GB 上均可在 4~8GB 显存内流畅训练。

---

## 快速运行命令

### 1. Whisper 语音识别（ASR）LoRA 微调

```bash
# 离线冒烟闭环（本地生成 16kHz 合成音调 WAV + 微型 Whisper LoRA 训练与转录）
python wsl2_5060ti_labs/04_audio_whisper_lora/train_whisper_lora.py --smoke-test

# 真实微调 Whisper-Small（传入本地 JSONL 清单，每行含 audio_path 与 text）
python wsl2_5060ti_labs/04_audio_whisper_lora/train_whisper_lora.py \
  --model-id openai/whisper-small --manifest ~/datasets/my_audio_manifest.jsonl \
  --steps 100 --hf-endpoint https://hf-mirror.com
```

### 2. SpeechT5 轻量语音合成（TTS）LoRA 微调

```bash
# 离线冒烟闭环（本地微型 SpeechT5 + HiFi-GAN 声码器并导出 tts_smoke_preview.wav）
python wsl2_5060ti_labs/04_audio_whisper_lora/train_tts_speecht5.py --smoke-test

# 真实微调 microsoft/speecht5_tts 音色与韵律（传入本地英文/拼音语音清单 JSONL）
python wsl2_5060ti_labs/04_audio_whisper_lora/train_tts_speecht5.py \
  --manifest ~/datasets/my_tts_manifest.jsonl --steps 120 --hf-endpoint https://hf-mirror.com
```

---

## 中文高拟真声音克隆进阶选型（16GB 显存）

若需要工业级中文零样本声音克隆与情感控制，在 Ubuntu 24.04 16GB 下可直接部署：
- **CosyVoice 2 / Fish-Speech**：均支持在 8~12GB 显存内做推理与 LoRA/SFT 说话人微调，推荐单独建一个 `.venv` 运行以免和 `transformers` 版本冲突；
- **GPT-SoVITS**：仅需 5 秒~1 分钟干声素材即可在 16GB 显存上完成音色微调与 WebUI 试听（通过 `.wslconfig` 的 `localhostForwarding=true` 直接在 Win10 浏览器访问）。
