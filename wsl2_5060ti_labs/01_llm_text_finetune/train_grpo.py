#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向一（文本输出微调）：GRPO 推理强化微调脚本（Group Relative Policy Optimization + QLoRA）

核心思想（DeepSeek-R1 式规则奖励微调）：
  对同一道题同步采样 num_generations（例如 4）条候选推理链，无需人工标注偏好对，
  而是用确定性规则函数（格式标签奖励 + 答案准确率奖励）对组内候选打分并归一化，
  强化推理正确且格式规范的策略轨迹。

16GB 显存适配：
  - 0.5B ~ 3B 模型配合 4-bit QLoRA + paged_adamw_8bit + gradient_checkpointing 可单卡运行；
  - 默认设置 TRL_DISABLE_VLLM=1 走原生 HF Rollout，避免额外常驻 vLLM 进程抢占 16GB 显存。
"""

from __future__ import annotations

import argparse
import json
import os
import re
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

DEFAULT_GRPO_FILE = CURR_DIR / "data" / "sample_grpo_zh.jsonl"
SYSTEM_PROMPT = (
    "请严格先在 <think>...</think> 中写出简明推理过程，"
    "再在 <answer>...</answer> 中给出最终简短答案。"
)


def load_grpo_records(data_file: Path) -> list[dict[str, str]]:
    """读取包含 prompt 与 expected 标准答案的推理题 JSONL 数据集。"""
    records: list[dict[str, str]] = []
    with data_file.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            prompt = str(item.get("prompt", "")).strip()
            expected = str(item.get("expected", "")).strip()
            if not prompt or not expected:
                raise ValueError(f"{data_file} 第 {line_no} 行缺少 prompt 或 expected 字段")
            formatted_prompt = f"{SYSTEM_PROMPT}\n\n问题：{prompt}\n解答："
            records.append({"prompt": formatted_prompt, "expected": expected})
    if not records:
        raise ValueError(f"GRPO 数据集 {data_file} 为空")
    return records


def _completion_to_text(completion: Any) -> str:
    """兼容 trl 传入纯字符串或对话列表格式的候选生成结果。"""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "\n".join(str(msg.get("content", "")) for msg in completion if isinstance(msg, dict))
    return str(completion)


def extract_answer_tag(text: str) -> str:
    """提取 <answer>...</answer> 内文本；缺失标签时返回去空白后的原文兜底。"""
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()


def format_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    """格式规则奖励：同时包含 <think> 推理块与 <answer> 答案块最高得 1.0 分。"""
    rewards: list[float] = []
    for comp in completions:
        text = _completion_to_text(comp)
        score = 0.0
        if re.search(r"<think>.*?</think>", text, flags=re.DOTALL | re.IGNORECASE):
            score += 0.5
        if re.search(r"<answer>.*?</answer>", text, flags=re.DOTALL | re.IGNORECASE):
            score += 0.5
        rewards.append(score)
    return rewards


def accuracy_reward_func(completions: list[Any], expected: list[str] | None = None, **kwargs: Any) -> list[float]:
    """准确率规则奖励：对比 <answer> 提取值与标准答案是否一致。"""
    if not expected:
        return [0.0 for _ in completions]
    rewards: list[float] = []
    for idx, comp in enumerate(completions):
        gold = str(expected[idx]).strip().lower()
        pred = extract_answer_tag(_completion_to_text(comp)).lower()
        hit = pred == gold or (gold in pred and len(pred) <= len(gold) + 16)
        rewards.append(1.0 if hit else 0.0)
    return rewards


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO 推理强化微调（规则奖励 + QLoRA）")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct", help="基座模型（16GB 推荐 0.5B~3B）")
    parser.add_argument("--data-file", default=str(DEFAULT_GRPO_FILE), help="含 prompt/expected 的推理题 JSONL")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "grpo_run"), help="输出目录")
    parser.add_argument("--num-generations", type=int, default=4, help="每道题组内采样条数（16GB 建议 2~4）")
    parser.add_argument("--max-prompt-length", type=int, default=256, help="最大输入提示长度")
    parser.add_argument("--max-completion-length", type=int, default=192, help="最大推理补全长度")
    parser.add_argument("--batch-size", type=int, default=2, help="每步批大小（需能被 num_generations 整除或由 trl 自动对齐）")
    parser.add_argument("--grad-accum", type=int, default=4, help="梯度累积步数")
    parser.add_argument("--epochs", type=float, default=2.0, help="训练轮数")
    parser.add_argument("--max-steps", type=int, default=-1, help="最大训练步数")
    parser.add_argument("--lr", type=float, default=1e-5, help="GRPO 策略学习率")
    parser.add_argument("--no-4bit", action="store_true", help="禁用 4-bit 量化，改用 BF16 LoRA")
    parser.add_argument("--use-vllm", action="store_true", help="启用 vLLM 加速 rollout（默认禁用防抢占 16GB 显存）")
    parser.add_argument("--hf-endpoint", default=None, help="可选 Hugging Face 镜像地址")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟测试：本地微型 Qwen2 + 规则奖励跑通 GRPO 闭环")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    common_utils.resolve_hf_endpoint(args.hf_endpoint)
    output_dir = common_utils.ensure_dir(args.output_dir)
    common_utils.warn_if_windows_drvfs(output_dir, purpose="GRPO 输出目录")

    if not args.use_vllm:
        # 关闭 vLLM 后台进程避免额外预占 16GB 显存
        os.environ.setdefault("TRL_DISABLE_VLLM", "1")

    try:
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        print(
            f"[缺少依赖] {exc}\n"
            "请先安装最新版文本微调依赖（需含 GRPOTrainer 的 trl>=0.15）："
            "bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile llm",
            file=sys.stderr,
        )
        return 1

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()
    records = load_grpo_records(Path(args.data_file))
    train_dataset = Dataset.from_list(records)
    print(f"[数据] 已加载 GRPO 推理样本 {len(records)} 条: {args.data_file}")

    use_4bit = (not args.no_4bit) and (not args.smoke_test) and dev["cuda_available"]
    if args.smoke_test:
        print("[冒烟模式] 正在本地构建微型 Qwen2 验证 GRPO 组内采样与规则奖励更新...")
        smoke_base_dir = output_dir / "smoke_base_model"
        smoke_base_dir.mkdir(parents=True, exist_ok=True)
        corpus = [r["prompt"] + "<think>ok</think><answer>" + r["expected"] + "</answer>" for r in records]
        tokenizer = lfc.build_offline_smoke_tokenizer(corpus, smoke_base_dir)
        tokenizer.padding_side = "left"
        cfg = Qwen2Config(
            vocab_size=len(tokenizer),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        model = Qwen2ForCausalLM(cfg).to(dev["device"], dtype=dev["amp_dtype"] if dev["cuda_available"] else torch.float32)
        model.save_pretrained(str(smoke_base_dir))
        base_model_ref = str(smoke_base_dir)
        args.num_generations = 2
        args.batch_size = 2
        args.grad_accum = 1
        args.max_prompt_length = 96
        args.max_completion_length = 24
        if args.max_steps <= 0:
            args.max_steps = 2
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        lfc.set_pad_token_if_missing(tokenizer)
        # 自回归组生成必须左填充，否则批内解码会接在 pad token 后面
        tokenizer.padding_side = "left"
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

    grpo_cfg_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir / "checkpoints"),
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "logging_steps": 1,
        "save_strategy": "no" if args.smoke_test else "epoch",
        "optim": optim_name,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "use_vllm": bool(args.use_vllm),
        "remove_unused_columns": False,
        "report_to": "none",
        "seed": args.seed,
    }
    grpo_args = lfc.build_trainer_config_compat(GRPOConfig, grpo_cfg_kwargs)
    trainer = lfc.build_trainer_compat(
        GRPOTrainer,
        model=model,
        args=grpo_args,
        train_dataset=train_dataset,
        peft_config=peft_config,
        tokenizer=tokenizer,
        extra_legacy_kwargs={"reward_funcs": [format_reward_func, accuracy_reward_func]},
    )

    adapter_dir = output_dir / "final_adapter"
    try:
        train_res = trainer.train()
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice("GRPO 推理强化微调"), file=sys.stderr)
        return 2

    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    vram_stats = common_utils.get_vram_stats_mb()
    meta = {
        "task": "grpo",
        "mode": "qlora_grpo",
        "is_peft": True,
        "smoke_test": args.smoke_test,
        "base_model": base_model_ref,
        "adapter_dir": str(adapter_dir),
        "train_loss": float(train_res.training_loss),
        "global_step": int(train_res.global_step),
        **vram_stats,
    }
    (output_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GRPO 完成] step={meta['global_step']} | loss={meta['train_loss']:.4f} | 峰值显存={meta['peak_allocated_mb']} MB | Adapter={adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
