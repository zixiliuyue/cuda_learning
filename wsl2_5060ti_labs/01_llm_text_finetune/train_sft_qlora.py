#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向一（文本输出微调）：指令监督微调脚本（Full SFT / BF16 LoRA / 4-bit QLoRA）

覆盖 RTX 5060 Ti 16GB 上的三种主流文本微调范式：
  - --mode full_sft : 0.5B ~ 1.5B 全参数微调（梯度检查点 + 8-bit 优化器，体验全参更新）
  - --mode lora     : 1.5B ~ 7B BF16 LoRA（不量化基座，适合小中模型高精度微调）
  - --mode qlora    : 7B ~ 14B 4-bit NF4 QLoRA（16GB 最核心主力方案）
  - --smoke-test    : 离线构建微型 Qwen2 + 本地中文数据，30 秒内跑通完整闭环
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

DEFAULT_DATA_FILE = CURR_DIR / "data" / "sample_alpaca_zh.jsonl"


def load_jsonl_records(data_file: Path) -> list[dict[str, str]]:
    """读取本地 Alpaca 格式 JSONL 数据集并标准化为统一文本字段。"""
    records: list[dict[str, str]] = []
    with data_file.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            if "text" in item and isinstance(item["text"], str):
                records.append({"text": item["text"]})
                continue
            instruction = str(item.get("instruction", "")).strip()
            inp = str(item.get("input", "")).strip()
            output = str(item.get("output", "")).strip()
            if not instruction or not output:
                raise ValueError(f"{data_file} 第 {line_no} 行缺少 instruction/output 或 text 字段")
            user_block = f"{instruction}\n补充输入：{inp}" if inp else instruction
            records.append({"text": f"### 指令：\n{user_block}\n\n### 回答：\n{output}"})
    if not records:
        raise ValueError(f"数据集 {data_file} 为空")
    return records


def build_sft_config_compat(sft_config_cls: Any, kwargs: dict[str, Any]) -> Any:
    """保留对外兼容入口，内部委托给统一签名适配函数。"""
    return lfc.build_trainer_config_compat(sft_config_cls, kwargs)


def build_sft_trainer_compat(
    sft_trainer_cls: Any,
    model: Any,
    args: Any,
    train_dataset: Any,
    peft_config: Any,
    tokenizer: Any,
    max_seq_len: int,
) -> Any:
    """保留对外兼容入口，内部委托给统一 Trainer 适配函数。"""
    return lfc.build_trainer_compat(
        sft_trainer_cls,
        model=model,
        args=args,
        train_dataset=train_dataset,
        peft_config=peft_config,
        tokenizer=tokenizer,
        extra_legacy_kwargs={"dataset_text_field": "text", "max_seq_length": max_seq_len},
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="文本输出微调实战（Full SFT / LoRA / QLoRA）")
    parser.add_argument("--mode", choices=["qlora", "lora", "full_sft"], default="qlora", help="微调范式")
    parser.add_argument("--model-id", default=None, help="基座模型 ID 或路径（full_sft 默认 0.5B，qlora 默认 1.5B/可换 7B/14B）")
    parser.add_argument("--dataset", default=None, help="可选 Hugging Face 数据集名（不填则用本地 --data-file）")
    parser.add_argument("--data-file", default=str(DEFAULT_DATA_FILE), help="本地 JSONL 微调数据路径")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "sft_run"), help="输出目录")
    parser.add_argument("--max-seq-len", type=int, default=1024, help="最大训练序列长度")
    parser.add_argument("--batch-size", type=int, default=2, help="单步微批大小")
    parser.add_argument("--grad-accum", type=int, default=4, help="梯度累积步数")
    parser.add_argument("--epochs", type=float, default=3.0, help="训练轮数")
    parser.add_argument("--max-steps", type=int, default=-1, help="最大步数（>0 时覆盖 epochs）")
    parser.add_argument("--lr", type=float, default=None, help="学习率（full_sft 默认 2e-5，LoRA/QLoRA 默认 2e-4）")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA 秩 r")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA 缩放系数 alpha")
    parser.add_argument("--hf-endpoint", default=None, help="可选 Hugging Face 镜像地址，如 https://hf-mirror.com")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟测试：本地构造微型 Qwen2 模型快速验证闭环")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    common_utils.resolve_hf_endpoint(args.hf_endpoint)
    output_dir = common_utils.ensure_dir(args.output_dir)
    common_utils.warn_if_windows_drvfs(output_dir, purpose="LLM 文本微调输出目录")

    try:
        import torch
        from datasets import Dataset, load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        print(
            f"[缺少依赖] {exc}\n"
            "请先安装文本微调依赖：bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile llm",
            file=sys.stderr,
        )
        return 1

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()

    model_id = args.model_id or ("Qwen/Qwen2.5-0.5B-Instruct" if args.mode == "full_sft" else "Qwen/Qwen2.5-1.5B-Instruct")
    lr = args.lr if args.lr is not None else (2e-5 if args.mode == "full_sft" else 2e-4)
    use_4bit = (args.mode == "qlora") and (not args.smoke_test) and dev["cuda_available"]
    is_peft = args.mode in ("qlora", "lora")

    print(f"[设备] {dev['gpu_name']} | mode={args.mode} | model={model_id} | lr={lr} | 精度={dev['amp_dtype_name']}")

    if args.dataset and not args.smoke_test:
        raw_ds = load_dataset(args.dataset, split="train[:1000]")
        if "text" not in raw_ds.column_names:
            raise ValueError(f"数据集 {args.dataset} 缺少 text 列")
        train_dataset = raw_ds
        sample_texts = raw_ds["text"][:20]
    else:
        records = load_jsonl_records(Path(args.data_file))
        train_dataset = Dataset.from_list(records)
        sample_texts = [r["text"] for r in records]
        print(f"[数据] 已加载本地中文语料 {len(records)} 条: {args.data_file}")

    if args.smoke_test:
        print(f"[冒烟模式] 本地构建微型 Qwen2 测试基座（mode={args.mode}，全程离线）...")
        smoke_base_dir = output_dir / "smoke_base_model"
        smoke_base_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = lfc.build_offline_smoke_tokenizer(sample_texts, smoke_base_dir)
        cfg = Qwen2Config(
            vocab_size=len(tokenizer),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=max(256, args.max_seq_len),
        )
        model = Qwen2ForCausalLM(cfg)
        model.save_pretrained(str(smoke_base_dir))
        base_model_ref = str(smoke_base_dir)
        model = model.to(dev["device"], dtype=dev["amp_dtype"] if dev["cuda_available"] else torch.float32)
        if args.max_steps <= 0:
            args.max_steps = 6
        args.batch_size = min(args.batch_size, 2)
        args.grad_accum = 1
        args.max_seq_len = min(args.max_seq_len, 192)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        lfc.set_pad_token_if_missing(tokenizer)
        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if use_4bit:
            model_kwargs["quantization_config"] = lfc.build_bnb_4bit_config(dev["amp_dtype"])
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = dev["amp_dtype"] if dev["cuda_available"] else torch.float32
            if dev["cuda_available"]:
                model_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        base_model_ref = model_id

    peft_config = lfc.build_default_lora_config(args.lora_r, args.lora_alpha) if is_peft else None

    # full_sft 在 16GB 下用 8-bit AdamW 可大幅压缩 0.5B~1.5B 参数的优化器状态；无 GPU 时回退 adamw_torch
    optim_name = "adamw_torch"
    if dev["cuda_available"] and not args.smoke_test:
        optim_name = "paged_adamw_8bit" if use_4bit else "adamw_bnb_8bit"

    use_bf16 = bool(dev["cuda_available"] and dev["bf16_supported"])
    use_fp16 = bool(dev["cuda_available"] and not use_bf16)

    sft_cfg_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir / "checkpoints"),
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": lr,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "logging_steps": 1 if args.smoke_test else 5,
        "save_strategy": "no" if args.smoke_test else "epoch",
        "optim": optim_name,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": not args.smoke_test,
        "report_to": "none",
        "dataset_text_field": "text",
        "max_length": args.max_seq_len,
        "packing": False,
        "seed": args.seed,
    }
    sft_config = build_sft_config_compat(SFTConfig, sft_cfg_kwargs)
    trainer = build_sft_trainer_compat(
        SFTTrainer,
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        peft_config=peft_config,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
    )

    save_dir = output_dir / ("final_adapter" if is_peft else "final_full_model")
    try:
        train_result = trainer.train()
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice(f"文本微调 ({args.mode})"), file=sys.stderr)
        return 2

    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))

    vram_stats = common_utils.get_vram_stats_mb()
    meta = {
        "task": "sft",
        "mode": args.mode,
        "is_peft": is_peft,
        "smoke_test": args.smoke_test,
        "base_model": base_model_ref,
        "adapter_dir": str(save_dir) if is_peft else None,
        "model_dir": str(save_dir),
        "train_loss": float(train_result.training_loss),
        "global_step": int(train_result.global_step),
        **vram_stats,
    }
    (output_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] step={meta['global_step']} | loss={meta['train_loss']:.4f} | 峰值显存={meta['peak_allocated_mb']} MB | 已保存: {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
