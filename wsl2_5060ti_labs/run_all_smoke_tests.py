#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WSL2 + RTX 5060 Ti 16GB 周末专题一键冒烟验收入口。

按顺序串行执行全部 5 个专题（文本输出微调含 SFT/DPO/GRPO/VLM、图片生成微调、
Mini-GPT 从零预训练、Whisper+SpeechT5 语音、ResNet+YOLO 视觉）的离线冒烟闭环，
避免并发抢占 16GB 显存。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

LABS_ROOT = Path(__file__).resolve().parent


@dataclass
class SmokeTask:
    """单个冒烟验收子任务定义。"""

    track_id: str
    name: str
    cmd: list[str]


def build_smoke_tasks(python_exe: str) -> list[SmokeTask]:
    """构造全部 5 个专题共 14 个端到端冒烟验证任务。"""
    return [
        SmokeTask(
            track_id="1",
            name="专题1 · 文本指令 QLoRA 微调 (微型 Qwen2)",
            cmd=[python_exe, str(LABS_ROOT / "01_llm_text_finetune" / "train_sft_qlora.py"), "--mode", "qlora", "--smoke-test"],
        ),
        SmokeTask(
            track_id="1",
            name="专题1 · 文本全量 Full SFT 微调 (微型 Qwen2)",
            cmd=[
                python_exe,
                str(LABS_ROOT / "01_llm_text_finetune" / "train_sft_qlora.py"),
                "--mode",
                "full_sft",
                "--output-dir",
                str(LABS_ROOT / "01_llm_text_finetune" / "outputs" / "full_sft_smoke"),
                "--smoke-test",
            ],
        ),
        SmokeTask(
            track_id="1",
            name="专题1 · 文本安全对比推理与 CPU 合并导出",
            cmd=[
                python_exe,
                str(LABS_ROOT / "01_llm_text_finetune" / "eval_and_merge.py"),
                "--merge-device",
                "cpu",
                "--merge-dir",
                str(LABS_ROOT / "01_llm_text_finetune" / "outputs" / "sft_run" / "merged"),
            ],
        ),
        SmokeTask(
            track_id="1",
            name="专题1 · 文本 DPO 偏好对齐微调",
            cmd=[python_exe, str(LABS_ROOT / "01_llm_text_finetune" / "train_dpo.py"), "--smoke-test"],
        ),
        SmokeTask(
            track_id="1",
            name="专题1 · 文本 GRPO 规则奖励强化微调",
            cmd=[python_exe, str(LABS_ROOT / "01_llm_text_finetune" / "train_grpo.py"), "--smoke-test"],
        ),
        SmokeTask(
            track_id="1",
            name="专题1 · 多模态 VLM (图文->文本) 微调",
            cmd=[python_exe, str(LABS_ROOT / "01_llm_text_finetune" / "train_vlm_text_qlora.py"), "--smoke-test"],
        ),
        SmokeTask(
            track_id="2",
            name="专题2 · 图片生成 LoRA 训练与定时采样预览",
            cmd=[python_exe, str(LABS_ROOT / "02_image_gen_finetune" / "train_image_lora.py"), "--mode", "smoke", "--sample-every", "3"],
        ),
        SmokeTask(
            track_id="2",
            name="专题2 · 图片生成微调前后左右对比图",
            cmd=[python_exe, str(LABS_ROOT / "02_image_gen_finetune" / "infer_compare_grid.py")],
        ),
        SmokeTask(
            track_id="3",
            name="专题3 · Mini-GPT 从零预训练与 KV-Cache 采样",
            cmd=[python_exe, str(LABS_ROOT / "03_scratch_nanogpt_cuda" / "train_scratch.py"), "--preset", "smoke"],
        ),
        SmokeTask(
            track_id="3",
            name="专题3 · Triton Fused RMSNorm 精度与速度对比",
            cmd=[python_exe, str(LABS_ROOT / "03_scratch_nanogpt_cuda" / "triton_fused_ops.py"), "--iters", "20"],
        ),
        SmokeTask(
            track_id="4",
            name="专题4 · Whisper 语音识别 LoRA 离线闭环",
            cmd=[python_exe, str(LABS_ROOT / "04_audio_whisper_lora" / "train_whisper_lora.py"), "--smoke-test"],
        ),
        SmokeTask(
            track_id="4",
            name="专题4 · SpeechT5 轻量 TTS 语音合成微调闭环",
            cmd=[python_exe, str(LABS_ROOT / "04_audio_whisper_lora" / "train_tts_speecht5.py"), "--smoke-test"],
        ),
        SmokeTask(
            track_id="5",
            name="专题5 · ResNet-18 合成纹理分类闭环",
            cmd=[python_exe, str(LABS_ROOT / "05_cv_resnet_vit_yolo" / "train_cls_resnet_vit.py"), "--smoke-test"],
        ),
        SmokeTask(
            track_id="5",
            name="专题5 · YOLO11 几何目标检测闭环",
            cmd=[python_exe, str(LABS_ROOT / "05_cv_resnet_vit_yolo" / "train_yolo_detect.py"), "--smoke-test"],
        ),
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一键运行 WSL2 5060 Ti 五大专题冒烟验证")
    parser.add_argument("--only", default="1,2,3,4,5", help="只运行指定专题编号，逗号分隔，例如 1,2")
    parser.add_argument("--skip-env", action="store_true", help="跳过前置环境体检脚本")
    parser.add_argument("--require-gpu", action="store_true", help="前置体检强制要求 GPU 算子测试通过")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected = {item.strip() for item in args.only.split(",") if item.strip()}
    py = sys.executable

    if not args.skip_env:
        env_cmd = [py, str(LABS_ROOT / "env" / "check_5060ti_env.py")]
        if args.require_gpu:
            env_cmd.append("--require-gpu")
        print(f"[前置体检] 执行: {' '.join(env_cmd)}")
        env_res = subprocess.run(env_cmd, cwd=LABS_ROOT)
        if env_res.returncode != 0:
            print("[中止] 环境体检未通过，请先按上方建议完成环境安装。", file=sys.stderr)
            return env_res.returncode

    tasks = [t for t in build_smoke_tasks(py) if t.track_id in selected]
    if not tasks:
        print(f"[错误] 未匹配到任何专题任务: {args.only}", file=sys.stderr)
        return 1

    results: list[tuple[str, int, float]] = []
    for idx, task in enumerate(tasks, start=1):
        print(f"\n[{idx}/{len(tasks)}] 开始执行: {task.name}")
        t0 = time.perf_counter()
        proc = subprocess.run(task.cmd, cwd=LABS_ROOT)
        cost = time.perf_counter() - t0
        results.append((task.name, proc.returncode, cost))
        if proc.returncode != 0:
            print(f"[失败] {task.name} 退出码={proc.returncode} (耗时 {cost:.1f}s)", file=sys.stderr)

    print("\n" + "=" * 76)
    print("  WSL2 + RTX 5060 Ti 16GB 五大专题冒烟汇总")
    print("=" * 76)
    failed = 0
    for name, code, cost in results:
        tag = "[PASS]" if code == 0 else f"[FAIL:{code}]"
        if code != 0:
            failed += 1
        print(f"  {tag:<10s} {name:<48s} ({cost:5.1f}s)")
    print("=" * 76)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
