# Win10 WSL2 (Ubuntu 24.04) + RTX 5060 Ti 16GB 周末实战专题

> **定位**：针对 Win10 + WSL2 Ubuntu 24.04 + RTX 5060 Ti 16GB (`sm_120`) 专门构建的 **5 大可实操练手专题**。  
> 其中把**微调清晰拆分成两个独立专题**：一个专攻 **大模型文本输出微调（Full SFT / QLoRA / DPO / VLM→Text）**，一个专攻 **图片生成微调（SDXL / FLUX.1 LoRA & DreamBooth）**；同时保留从零手搓 Mini-GPT + Triton、Whisper 语音与 ResNet/ViT/YOLO 实战。

---

## 一、Win10 开启 WSL2 + Ubuntu 24.04 前置准备（10 分钟搞定）

### 1. Windows 10 宿主机操作（PowerShell 管理员）

```powershell
# 1) 安装并启用 WSL2 与 Ubuntu 24.04
wsl --install -d Ubuntu-24.04
wsl --set-default-version 2

# 2) 确保宿主 Windows 10 已安装支持 RTX 5060 Ti 的 NVIDIA 驱动
#    注：2026年10月起 NVIDIA 已停止 Win10 常规功能更新，已有支持 5060 Ti 的驱动仍可正常映射 CUDA 到 WSL2。
#    技巧：若主板/CPU 带核显，建议把显示器插在核显上，可多释放 ~1~1.5GB 显存给训练！
```

### 2. 配置 `.wslconfig` 防止加载大模型时内存爆炸

将仓库中的 [`env/wslconfig.example`](env/wslconfig.example) 复制为 `C:\Users\<你的用户名>\.wslconfig`（给足 `memory` 与 `swap=16GB`），并在 PowerShell 重启 WSL2：

```powershell
wsl --shutdown
```

### 3. 在 Ubuntu 24.04 原生目录建环境（不要放 `/mnt/c`）

```bash
mkdir -p ~/code && cd ~/code
git clone git@github.com:zixiliuyue/cuda_learning.git
cd cuda_learning

# 一键安装 PyTorch (cu128+ 适配 sm_120) 与全部专题依赖
bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile all --hf-mirror https://hf-mirror.com

# 激活虚拟环境并执行 5060 Ti 硬件算子真跑体检
source wsl2_5060ti_labs/.venv/bin/activate
python wsl2_5060ti_labs/env/check_5060ti_env.py --require-gpu
```

*(警告：WSL2 内**绝对不要**执行 `apt install nvidia-driver-*`，否则会破坏 Windows 驱动映射。)*

---

## 二、五大专题一览（双微调专题独立拆分）

| 专题目录 | 核心定位 | 16GB 实操覆盖范围 | 离线冒烟验证 | 详细文档 |
| :--- | :--- | :--- | :--- | :--- |
| **`01_llm_text_finetune/`** | **微调专题 A · 文本输出微调** | `0.5B~1.5B` Full SFT、`7B~14B` 4-bit QLoRA、**DPO / GRPO 强化微调**、**Qwen2.5-VL-7B** 图文→文本、**LLaMA-Factory** | `train_sft_qlora.py` / `train_dpo.py` / `train_grpo.py` / `train_vlm_text_qlora.py --smoke-test` | [专题 A 说明](01_llm_text_finetune/README.md) |
| **`02_image_gen_finetune/`** | **微调专题 B · 图片生成微调** | **SD 1.5 / SDXL / FLUX.1 (schnell/dev) LoRA**、定时预览出图、**同种子左右对比生图**、ComfyUI 接入 | `train_image_lora.py --mode smoke --sample-every 3` + `infer_compare_grid.py` | [专题 B 说明](02_image_gen_finetune/README.md) |
| **`03_scratch_nanogpt_cuda/`** | **从零手搓与算子** | 从零预训练 Mini-GPT (`smoke/tiny/small/medium`) + **Triton Fused RMSNorm** | `--preset smoke` + `triton_fused_ops.py` | [专题三说明](03_scratch_nanogpt_cuda/README.md) |
| **`04_audio_whisper_lora/`** | **语音识别与合成微调** | **Whisper ASR LoRA** + **SpeechT5 TTS 语音合成微调**（附 CosyVoice/GPT-SoVITS 选型） | `train_whisper_lora.py` / `train_tts_speecht5.py --smoke-test` | [专题四说明](04_audio_whisper_lora/README.md) |
| **`05_cv_resnet_vit_yolo/`** | **传统深度学习与 CV** | ResNet-18/50 & ViT-Tiny/Base 分类（BF16 AMP + `torch.compile`）+ **YOLO11** 检测 | `--smoke-test`（合成纹理分类 + 几何框检测） | [专题五说明](05_cv_resnet_vit_yolo/README.md) |

---

## 三、周末两天练手流程

### 第一步：先跑通全仓一键冒烟闭环（验证 1~5 全模块代码与显存）

```bash
python wsl2_5060ti_labs/run_all_smoke_tests.py --require-gpu
```

### 第二步：周六实战「微调专题 A（文本）」+「手搓 Mini-GPT」

```bash
# 1. 0.5B 全量微调（Full SFT）与 7B QLoRA 对比
python wsl2_5060ti_labs/01_llm_text_finetune/train_sft_qlora.py \
  --mode full_sft --model-id Qwen/Qwen2.5-0.5B-Instruct --epochs 3 --hf-endpoint https://hf-mirror.com
python wsl2_5060ti_labs/01_llm_text_finetune/train_sft_qlora.py \
  --mode qlora --model-id Qwen/Qwen2.5-7B-Instruct --max-seq-len 1024 --epochs 3 --hf-endpoint https://hf-mirror.com
python wsl2_5060ti_labs/01_llm_text_finetune/eval_and_merge.py --hf-endpoint https://hf-mirror.com

# 2. 7B DPO 偏好对齐 & Qwen2.5-VL 图文→文本 QLoRA
python wsl2_5060ti_labs/01_llm_text_finetune/train_dpo.py --model-id Qwen/Qwen2.5-7B-Instruct --hf-endpoint https://hf-mirror.com

# 3. 从零预训练 15M Mini-GPT + Triton Fused RMSNorm
python wsl2_5060ti_labs/03_scratch_nanogpt_cuda/train_scratch.py --preset tiny --steps 300 --use-triton
```

### 第三步：周日实战「微调专题 B（图片生成）」+「Whisper / CV」

```bash
# 1. 训练 SDXL / FLUX.1 图片生成 LoRA，并生成同种子 Base vs LoRA 左右对比图
python wsl2_5060ti_labs/02_image_gen_finetune/train_image_lora.py \
  --mode sdxl --resolution 512 --max-steps 120 --hf-endpoint https://hf-mirror.com
python wsl2_5060ti_labs/02_image_gen_finetune/infer_compare_grid.py --hf-endpoint https://hf-mirror.com

# 2. ResNet-18 CIFAR-10 与 YOLO11 目标检测实战
python wsl2_5060ti_labs/05_cv_resnet_vit_yolo/train_cls_resnet_vit.py --arch resnet18 --dataset cifar10 --epochs 15 --compile
python wsl2_5060ti_labs/05_cv_resnet_vit_yolo/train_yolo_detect.py --model yolo11n.pt --epochs 30 --imgsz 640
```

---

## 四、目录结构

```text
wsl2_5060ti_labs/
├── README.md                          # 本指南
├── common_utils.py                    # 设备探测、Blackwell 精度初始化、WSL2 /mnt 检查、显存/JSONL 监控
├── run_all_smoke_tests.py             # 五大专题一键串行冒烟验收脚本
├── env/                               # Win10 + WSL2 Ubuntu 24.04 环境脚本、依赖清单与 .wslconfig 模板
├── 01_llm_text_finetune/              # 微调专题 A：Full SFT / QLoRA / DPO / VLM→Text
├── 02_image_gen_finetune/             # 微调专题 B：SDXL / FLUX.1 LoRA & DreamBooth + 对比出图
├── 03_scratch_nanogpt_cuda/           # 从零预训练 Mini-GPT + Triton Fused RMSNorm
├── 04_audio_whisper_lora/             # Whisper 语音识别 LoRA 微调
└── 05_cv_resnet_vit_yolo/             # ResNet / ViT 分类与 YOLO11 目标检测
```
