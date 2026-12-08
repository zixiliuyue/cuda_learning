#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向一（文本输出微调）：DPO 偏好对齐实战（Direct Preference Optimization + QLoRA）

为什么能在 16GB 显存上跑 7B/8B 模型的 DPO？
  标准 DPO 需要策略模型（Policy）和参考模型（Reference）两份权重；
  在 trl 的 DPOTrainer 中传入 peft_config 后，框架会在不加载独立参考模型的前提下，
  动态禁用 LoRA 适配器（disable_adapter）来算参考对数概率，显存占用减半！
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

DEFAULT_DPO_FILE = CURR_DIR / "data" / "sample_dpo_zh.jsonl"


def load_dpo_records(data_file: Path) -> list[dict[str, str]]:
    """读取 prompt / chosen / rejected 三元组 JSONL 偏好数据。"""
    records: list[dict[str, str]] = []
    with data_file.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            for key in ("prompt", "chosen", "rejected"):
                if not item.get(key) or not isinstance(item[key], str):
                    raise ValueError(f"{data_file} 第 {line_no} 行缺少有效字段 '{key}'")
            records.append(
                {
                    "prompt": f"### 指令：\n{item['prompt'].strip()}\n\n### 回答：\n",
                    "chosen": item["chosen"].strip(),
                    "rejected": item["rejected"].strip(),
                }
            )
    if not records:
        raise ValueError(f"DPO 数据集 {data_file} 为空")
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="7B/8B 大模型 DPO 偏好对齐微调（QLoRA 省显存版）")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct", help="已 SFT 的基座模型（或直接用 Instruct 模型）")
    parser.add_argument("--data-file", default=str(DEFAULT_DPO_FILE), help="prompt/chosen/rejected JSONL 数据路径")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "dpo_run"), help="输出目录")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO KL 惩罚系数 beta")
    parser.add_argument("--max-length", type=int, default=512, help="最大总长度（prompt + response）")
    parser.add_argument("--max-prompt-length", type=int, default=256, help="最大 prompt 长度")
    parser.add_argument("--batch-size", type=int, default=1, help="单卡 DPO 每批样本数（16GB 7B 建议 1）")
    parser.add_argument("--grad-accum", type=int, default=4, help="梯度累积步数")
    parser.add_argument("--epochs", type=float, default=2.0, help="训练轮数")
    parser.add_argument("--max-steps", type=int, default=-1, help="最大步数")
    parser.add_argument("--lr", type=float, default=5e-6, help="DPO 典型学习率（远小于 SFT）")
    parser.add_argument("--no-4bit", action="store_true", help="禁用 4-bit 量化，改用 BF16 LoRA DPO")
    parser.add_argument("--hf-endpoint", default=None, help="可选 Hugging Face 镜像地址")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟测试：微型 Qwen2 + 本地 DPO 样本")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    common_utils.resolve_hf_endpoint(args.hf_endpoint)
    output_dir = common_utils.ensure_dir(args.output_dir)
    common_utils.warn_if_windows_drvfs(output_dir, purpose="DPO 输出目录")

    try:
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        print(
            f"[缺少依赖] {exc}\n"
            "请先安装文本微调依赖：bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile llm",
            file=sys.stderr,
        )
        return 1

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()
    records = load_dpo_records(Path(args.data_file))
    train_dataset = Dataset.from_list(records)
    print(f"[数据] 已加载 DPO 偏好三元组 {len(records)} 条: {args.data_file}")

    use_4bit = (not args.no_4bit) and (not args.smoke_test) and dev["cuda_available"]

    if args.smoke_test:
        print("[冒烟模式] 正在构建本地微型 Qwen2 模型验证 DPO 偏好对齐...")
        smoke_base_dir = output_dir / "smoke_base_model"
        smoke_base_dir.mkdir(parents=True, exist_ok=True)
        corpus = [r["prompt"] + r["chosen"] + r["rejected"] for r in records]
        tokenizer = lfc.build_offline_smoke_tokenizer(corpus, smoke_base_dir)
        cfg = Qwen2Config(
            vocab_size=len(tokenizer),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=max(256, args.max_length),
        )
        model = Qwen2ForCausalLM(cfg).to(dev["device"], dtype=dev["amp_dtype"] if dev["cuda_available"] else torch.float32)
        model.save_pretrained(str(smoke_base_dir))
        base_model_ref = str(smoke_base_dir)
        if args.max_steps <= 0:
            args.max_steps = 4
        args.batch_size = 1
        args.grad_accum = 1
        args.max_length = min(args.max_length, 192)
        args.max_prompt_length = min(args.max_prompt_length, 96)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        lfc.set_pad_token_if_missing(tokenizer)
        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if use_4bit:
            model_kwargs["quantization_config"] = lfc.build_bnb_4bit_config(dev["amp_dtype"])
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = dev["amp_dtype"] if dev["cuda_available"] else torch.float32
            if dev["cuda_available"]:
                model_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)
        model.config.use_cache = False
        base_model_ref = args.model_id

    peft_config = lfc.build_default_lora_config(r=16, alpha=32)
    use_bf16 = bool(dev["cuda_available"] and dev["bf16_supported"])
    use_fp16 = bool(dev["cuda_available"] and not use_bf16)
    optim_name = "paged_adamw_8bit" if use_4bit else "adamw_torch"

    dpo_cfg_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir / "checkpoints"),
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "beta": args.beta,
        "max_length": args.max_length,
        "max_prompt_length": args.max_prompt_length,
        "logging_steps": 1 if args.smoke_test else 5,
        "save_strategy": "no" if args.smoke_test else "epoch",
        "optim": optim_name,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": not args.smoke_test,
        "remove_unused_columns": False,
        "report_to": "none",
        "seed": args.seed,
    }
    dpo_args = lfc.build_trainer_config_compat(DPOConfig, dpo_cfg_kwargs)
    trainer = lfc.build_trainer_compat(
        DPOTrainer,
        model=model,
        args=dpo_args,
        train_dataset=train_dataset,
        peft_config=peft_config,
        tokenizer=tokenizer,
        extra_legacy_kwargs={
            "beta": args.beta,
            "max_length": args.max_length,
            "max_prompt_length": args.max_prompt_length,
        },
    )

    adapter_dir = output_dir / "final_adapter"
    try:
        train_res = trainer.train()
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice("DPO 偏好对齐"), file=sys.stderr)
        return 2

    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    vram_stats = common_utils.get_vram_stats_mb()
    meta = {
        "task": "dpo",
        "mode": "qlora_dpo",
        "is_peft": True,
        "smoke_test": args.smoke_test,
        "base_model": base_model_ref,
        "adapter_dir": str(adapter_dir),
        "train_loss": float(train_res.training_loss),
        "global_step": int(train_res.global_step),
        **vram_stats,
    }
    (output_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DPO 完成] step={meta['global_step']} | loss={meta['train_loss']:.4f} | 峰值显存={meta['peak_allocated_mb']} MB | Adapter={adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
