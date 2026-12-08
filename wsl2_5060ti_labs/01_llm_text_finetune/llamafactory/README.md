# LLaMA-Factory 一键微调模板（RTX 5060 Ti 16GB + WSL2）

本目录提供与仓内 `sample_alpaca_zh.jsonl`、`sample_dpo_zh.jsonl` 直接打通的 LLaMA-Factory 声明式 YAML 配置与 `dataset_info.json`，无需写训练代码即可通过 CLI 或 WebUI 调参训练。

---

## 1. 在 WSL2 Ubuntu 24.04 中安装 LLaMA-Factory

```bash
# 建议先激活已安装 PyTorch cu128+ 的虚拟环境
source wsl2_5060ti_labs/.venv/bin/activate

# 克隆并安装 LLaMA-Factory（--no-deps 避免意外覆盖 cu128 版 torch）
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git ~/code/LLaMA-Factory
pip install -e ~/code/LLaMA-Factory[metrics]
```

---

## 2. 一键命令行训练（使用本目录自带数据与 16GB 调优配置）

```bash
cd wsl2_5060ti_labs/01_llm_text_finetune/llamafactory

# 如需国内 Hugging Face 镜像
export HF_ENDPOINT=https://hf-mirror.com

# (1) 运行 Qwen2.5-7B 4-bit QLoRA SFT 微调
llamafactory-cli train qwen25_7b_qlora_sft.yaml

# (2) 运行 Qwen2.5-7B 4-bit QLoRA DPO 偏好对齐
llamafactory-cli train qwen25_7b_qlora_dpo.yaml
```

---

## 3. 启动可视化 WebUI（在 Windows 10 浏览器直接操作）

因 [`wslconfig.example`](../../env/wslconfig.example) 已开启 `localhostForwarding=true`，在 WSL2 启动服务后可直接用 Windows 浏览器打开 `http://localhost:7860`：

```bash
cd wsl2_5060ti_labs/01_llm_text_finetune/llamafactory
llamafactory-cli webui
```
