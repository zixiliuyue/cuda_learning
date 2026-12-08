#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向一（文本输出微调）：16GB 显存安全版效果对比 + 权重合并导出脚本。

关键工程优化（解决 7B / 14B 模型合并爆显存问题）：
  1. 对比推理阶段支持 --eval-4bit：以 4-bit NF4 加载 7B/14B 基座并通过 disable_adapter()
     同卡对比微调前后回复，避免 14B BF16（~28GB）直接 OOM；
  2. 合并导出阶段默认通过 --merge-device cpu 在 WSL2 内存+Swap 中以 BF16 加载基座执行
     merge_and_unload()，既避开 4-bit 原地合并的量化误差，又防止 16GB 显存溢出。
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
if str(CURR_DIR) not in sys.path:
    sys.path.insert(0, str(CURR_DIR))

import common_utils  # noqa: E402
import llm_finetune_common as lfc  # noqa: E402


def generate_answer(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int, device: str) -> str:
    """统一文本生成封装，确保推理阶段关闭梯度并仅解码新增生成片段。"""
    import torch

    formatted = f"### 指令：\n{prompt}\n\n### 回答：\n"
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def merge_lora_safely(
    base_model_id: str,
    adapter_dir: str,
    merge_out: Path,
    dtype: Any,
    merge_device: str = "cpu",
) -> None:
    """以未量化 BF16/FP32 基座执行 merge_and_unload()，默认在 CPU 内存合并以保护 16GB 显存。"""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[安全合并] 以 {dtype} 在设备 '{merge_device}' 加载基座执行 merge_and_unload() -> {merge_out}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    lfc.set_pad_token_if_missing(tokenizer)
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype, "trust_remote_code": True}
    if merge_device != "auto":
        load_kwargs["device_map"] = {"": merge_device}
    else:
        load_kwargs["device_map"] = "auto"

    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merge_out))
    tokenizer.save_pretrained(str(merge_out))
    del merged, peft_model, base_model
    gc.collect()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_out = CURR_DIR / "outputs" / "sft_run"
    parser = argparse.ArgumentParser(description="文本微调效果对比与 16GB 安全合并导出")
    parser.add_argument("--run-dir", default=str(default_out), help="训练脚本输出目录（含 run_meta.json）")
    parser.add_argument("--base-model", default=None, help="可选：手动指定基座模型路径/ID")
    parser.add_argument("--adapter-dir", default=None, help="可选：手动指定 LoRA Adapter 目录")
    parser.add_argument("--prompt", default="为什么 Blackwell 架构显卡在 WSL2 下必须使用 CUDA 12.8 或更高版本的 PyTorch？", help="测试问题")
    parser.add_argument("--max-new-tokens", type=int, default=96, help="最大生成 token 数")
    parser.add_argument("--eval-4bit", action="store_true", help="推理对比阶段启用 4-bit 量化基座（7B/14B 强烈建议开启防 OOM）")
    parser.add_argument("--merge-dir", default=None, help="可选：合并 LoRA 后的完整模型导出目录")
    parser.add_argument("--merge-device", choices=["cpu", "cuda", "auto"], default="cpu", help="执行权重合并的设备（默认 cpu 防 7B/14B 爆显存）")
    parser.add_argument("--hf-endpoint", default=None, help="可选 Hugging Face 镜像地址")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.resolve_hf_endpoint(args.hf_endpoint)
    run_dir = Path(args.run_dir)
    meta_file = run_dir / "run_meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}

    is_peft = bool(meta.get("is_peft", True))
    base_model_id = args.base_model or meta.get("base_model")
    model_dir = meta.get("model_dir")
    adapter_dir = args.adapter_dir or meta.get("adapter_dir") or str(run_dir / "final_adapter")

    if is_peft and not base_model_id:
        print("[错误] 未找到基座模型信息，请先运行训练脚本或显式传入 --base-model", file=sys.stderr)
        return 1

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print(f"[缺少依赖] {exc}", file=sys.stderr)
        return 1

    dev = common_utils.configure_blackwell_torch()
    dtype = dev["amp_dtype"] if dev["cuda_available"] else torch.float32

    if not is_peft and model_dir:
        print(f"[加载全量微调模型] {model_dir} | 设备={dev['device']}")
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        lfc.set_pad_token_if_missing(tokenizer)
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, trust_remote_code=True).to(dev["device"])
        model.eval()
        ans = generate_answer(model, tokenizer, args.prompt, args.max_new_tokens, dev["device"])
        print("=" * 64)
        print(f"问题：{args.prompt}\n[全量微调输出]\n{ans or '(空输出)'}")
        print("=" * 64)
        return 0

    use_4bit_eval = bool(args.eval_4bit and dev["cuda_available"] and not meta.get("smoke_test", False))
    print(f"[加载 LoRA 对比] 基座={base_model_id} | Adapter={adapter_dir} | 4bit评估={use_4bit_eval}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    lfc.set_pad_token_if_missing(tokenizer)

    eval_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if use_4bit_eval:
        eval_kwargs["quantization_config"] = lfc.build_bnb_4bit_config(dtype)
        eval_kwargs["device_map"] = "auto"
    else:
        eval_kwargs["torch_dtype"] = dtype

    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, **eval_kwargs)
    if not use_4bit_eval:
        base_model = base_model.to(dev["device"])
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    peft_model.eval()

    target_dev = str(next(peft_model.parameters()).device)
    print("=" * 64)
    print(f"测试问题：{args.prompt}")
    print("-" * 64)
    with peft_model.disable_adapter():
        before = generate_answer(peft_model, tokenizer, args.prompt, args.max_new_tokens, target_dev)
    after = generate_answer(peft_model, tokenizer, args.prompt, args.max_new_tokens, target_dev)
    print(f"[微调前基座输出]\n{before or '(空输出)'}\n")
    print(f"[微调后 LoRA 输出]\n{after or '(空输出)'}")
    print("=" * 64)

    if args.merge_dir:
        merge_out = common_utils.ensure_dir(args.merge_dir)
        if use_4bit_eval:
            # 4-bit 基座不适合原地直接 merge，先释放评估实例再以 BF16 在内存安全合并
            del peft_model, base_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            merge_lora_safely(base_model_id, adapter_dir, merge_out, dtype=dtype, merge_device=args.merge_device)
        elif args.merge_device == "cpu" and dev["cuda_available"]:
            peft_model = peft_model.to("cpu")
            merged = peft_model.merge_and_unload()
            merged.save_pretrained(str(merge_out))
            tokenizer.save_pretrained(str(merge_out))
        else:
            merged = peft_model.merge_and_unload()
            merged.save_pretrained(str(merge_out))
            tokenizer.save_pretrained(str(merge_out))
        print(f"[完成] 独立合并模型已保存: {merge_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
