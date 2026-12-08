#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向二：从零手搓 Mini-GPT 预训练脚本（BF16 AMP + 余弦退火 + Triton 可选融合算子）。

特点：
  1. 内置四档算力预设（smoke / tiny / small / medium），直接对应 16GB 显存下的不同学习目标；
  2. 支持离线字符级分词（零外部词表下载）与 tiktoken BPE 分词；
  3. 完整展示余弦学习率预热、梯度裁剪、梯度累积、验证集评估、模型保存与 KV-Cache 文本续写。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

LABS_ROOT = Path(__file__).resolve().parents[1]
if str(LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(LABS_ROOT))
CURR_DIR = Path(__file__).resolve().parent
if str(CURR_DIR) not in sys.path:
    sys.path.insert(0, str(CURR_DIR))

import common_utils  # noqa: E402

DEFAULT_CORPUS = CURR_DIR / "data" / "sample_corpus.txt"


class CharTokenizer:
    """零依赖字符级分词器，保证在任意离线场景都能直接做从零预训练。"""

    def __init__(self, text: str) -> None:
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos.get(i, "") for i in ids)


def build_tokenizer(text: str, mode: str):
    """按参数选择字符分词或 tiktoken BPE 分词。"""
    if mode == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")

        class _TiktokenWrapper:
            vocab_size = enc.n_vocab

            @staticmethod
            def encode(s: str) -> list[int]:
                return enc.encode(s, disallowed_special=())

            @staticmethod
            def decode(ids: list[int]) -> str:
                return enc.decode(ids)

        return _TiktokenWrapper()
    return CharTokenizer(text)


def get_cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    """带线性预热的余弦学习率调度。"""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def sample_batch(data_tensor, batch_size: int, seq_len: int, device: str):
    """从一维 token 序列随机切片构造自回归预测批数据 (x, y)。"""
    import torch

    max_start = len(data_tensor) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"语料 token 数 ({len(data_tensor)}) 太少，无法切片长度 {seq_len + 1}，请增大语料或减小 max_seq_len")
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data_tensor[i : i + seq_len] for i in starts]).to(device)
    y = torch.stack([data_tensor[i + 1 : i + 1 + seq_len] for i in starts]).to(device)
    return x, y


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从零手搓现代 Mini-GPT 预训练（RoPE+GQA+SwiGLU）")
    parser.add_argument("--preset", choices=["smoke", "tiny", "small", "medium"], default="tiny", help="模型规模预设")
    parser.add_argument("--data", default=str(DEFAULT_CORPUS), help="训练文本语料路径")
    parser.add_argument("--tokenizer", choices=["char", "tiktoken"], default="char", help="分词器类型")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "minigpt"), help="日志与权重输出目录")
    parser.add_argument("--steps", type=int, default=0, help="训练总步数（0 则按预设自动选取）")
    parser.add_argument("--batch-size", type=int, default=8, help="微批大小")
    parser.add_argument("--grad-accum", type=int, default=2, help="梯度累积步数")
    parser.add_argument("--lr", type=float, default=6e-4, help="最大学习率")
    parser.add_argument("--use-triton", action="store_true", help="启用 Triton Fused RMSNorm（需 WSL2 GPU + triton）")
    parser.add_argument("--compile", action="store_true", help="开启 torch.compile 算子融合加速")
    parser.add_argument("--prompt", default="GPU 编程的核心", help="训练结束后用于 KV-Cache 生成测试的起始提示词")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    output_dir = common_utils.ensure_dir(args.output_dir)
    common_utils.warn_if_windows_drvfs(args.data, purpose="训练语料")

    try:
        import torch
    except ImportError as exc:
        print(f"[缺少依赖] {exc}，请先安装 PyTorch。", file=sys.stderr)
        return 1

    from model_gpt import GPTConfig, MiniGPT, PRESET_CONFIGS  # noqa: E402

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()

    raw_text = Path(args.data).read_text(encoding="utf-8")
    # 小样例语料重复若干遍以确保即使长窗口 (512) 也能切成足够多的训练样本
    if len(raw_text) < 4096:
        raw_text = (raw_text + "\n") * 20

    tokenizer = build_tokenizer(raw_text, args.tokenizer)
    tokens = tokenizer.encode(raw_text)
    split_idx = int(len(tokens) * 0.9)
    train_ids = torch.tensor(tokens[:split_idx], dtype=torch.long)
    val_ids = torch.tensor(tokens[split_idx:], dtype=torch.long)

    preset = dict(PRESET_CONFIGS[args.preset])
    if args.preset == "smoke":
        preset["max_seq_len"] = min(preset["max_seq_len"], max(32, len(val_ids) - 2))
    seq_len = min(preset["max_seq_len"], max(32, len(val_ids) - 2))
    preset["max_seq_len"] = seq_len

    cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        use_triton_norm=args.use_triton,
        **preset,
    )
    model = MiniGPT(cfg).to(dev["device"])
    if args.compile and hasattr(torch, "compile"):
        print("[编译] 正在执行 torch.compile() 融合计算图...")
        model = torch.compile(model)

    total_steps = args.steps if args.steps > 0 else (25 if args.preset == "smoke" else 200)
    batch_size = min(args.batch_size, 4) if args.preset == "smoke" else args.batch_size
    grad_accum = 1 if args.preset == "smoke" else args.grad_accum
    warmup_steps = max(2, total_steps // 10)

    print(
        f"[模型] preset={args.preset} | 参数量={model.count_parameters() / 1e6:.2f}M | "
        f"vocab={cfg.vocab_size} | seq_len={seq_len} | triton_norm={args.use_triton} | 设备={dev['gpu_name']}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    use_amp = bool(dev["cuda_available"])
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not dev["bf16_supported"]))
    logger = common_utils.MetricsLogger(output_dir / "metrics.jsonl")

    last_loss = 0.0
    t_start = time.perf_counter()
    try:
        for step in range(total_steps):
            model.train()
            lr = get_cosine_lr(step, total_steps, warmup_steps, args.lr, args.lr * 0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum):
                xb, yb = sample_batch(train_ids, batch_size, seq_len, dev["device"])
                with torch.amp.autocast(device_type=dev["device"], dtype=dev["amp_dtype"], enabled=use_amp):
                    _, loss, _ = model(xb, targets=yb)
                    scaled_loss = loss / grad_accum
                scaler.scale(scaled_loss).backward()
                accum_loss += loss.item() / grad_accum

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            last_loss = accum_loss

            if step == 0 or (step + 1) % max(1, total_steps // 10) == 0 or step == total_steps - 1:
                model.eval()
                with torch.no_grad():
                    vx, vy = sample_batch(val_ids, min(batch_size, 4), seq_len, dev["device"])
                    with torch.amp.autocast(device_type=dev["device"], dtype=dev["amp_dtype"], enabled=use_amp):
                        _, vloss, _ = model(vx, targets=vy)
                rec = logger.log(step + 1, {"train_loss": round(accum_loss, 4), "val_loss": round(vloss.item(), 4), "lr": lr})
                print(
                    f"  step {step + 1:4d}/{total_steps} | train_loss={accum_loss:.4f} | "
                    f"val_loss={vloss.item():.4f} | lr={lr:.2e} | peak_vram={rec['peak_allocated_mb']} MB"
                )
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice("Mini-GPT 从零预训练"), file=sys.stderr)
        return 2

    elapsed = time.perf_counter() - t_start
    ckpt_path = output_dir / f"minigpt_{args.preset}.pt"
    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(), "last_loss": last_loss}, ckpt_path)

    # 使用训练后的模型执行 KV Cache 自回归采样
    prompt_ids = tokenizer.encode(args.prompt) or [0]
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev["device"])
    gen_ids = model.generate(inp, max_new_tokens=60, temperature=0.8, top_k=20, use_kv_cache=True)
    generated_text = tokenizer.decode(gen_ids[0].tolist())
    print("-" * 64)
    print(f"[预训练完成] 耗时={elapsed:.2f}s | 权重={ckpt_path}")
    print(f"[KV-Cache 续写采样]\n{generated_text}")
    print("-" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
