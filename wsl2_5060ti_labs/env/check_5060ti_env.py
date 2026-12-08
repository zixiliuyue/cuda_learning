#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WSL2 + RTX 5060 Ti 16GB (Blackwell sm_120) 运行环境体检脚本。

核心目的：
  1. 确认 PyTorch 是否正确识别到 GPU，以及 CUDA Toolkit 是否满足 Blackwell (sm_120) >= 12.8 要求；
  2. 直接在 GPU 上跑一次 BF16 矩阵乘与可选 FP8 张量计算，提前捕获 "no kernel image" 等二进制不匹配问题；
  3. 盘点四大练手方向各自依赖包是否已安装就位，给出精确缺失提示。
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

# 将专题根目录加入模块搜索路径，保证从任意目录执行都能导入 common_utils
LABS_ROOT = Path(__file__).resolve().parents[1]
if str(LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(LABS_ROOT))

import common_utils  # noqa: E402

# 五个专题各自的关键 Python 依赖清单（包名 -> 展示名）
TRACK_PACKAGES: dict[str, list[tuple[str, str]]] = {
    "01_llm_text_finetune": [
        ("transformers", "transformers"),
        ("peft", "peft"),
        ("trl", "trl"),
        ("bitsandbytes", "bitsandbytes"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
    ],
    "02_image_gen_finetune": [
        ("diffusers", "diffusers"),
        ("peft", "peft"),
        ("safetensors", "safetensors"),
        ("PIL", "Pillow"),
    ],
    "03_scratch_nanogpt_cuda": [
        ("numpy", "numpy"),
        ("tiktoken", "tiktoken"),
        ("triton", "triton"),
    ],
    "04_audio_whisper_lora": [
        ("transformers", "transformers"),
        ("peft", "peft"),
        ("torchaudio", "torchaudio"),
        ("soundfile", "soundfile"),
    ],
    "05_cv_resnet_vit_yolo": [
        ("torchvision", "torchvision"),
        ("timm", "timm"),
        ("ultralytics", "ultralytics"),
        ("PIL", "Pillow"),
    ],
}


def check_packages() -> dict[str, dict[str, bool]]:
    """逐个探测各专题所需 Python 包是否可正常导入。"""
    status: dict[str, dict[str, bool]] = {}
    for track, pkgs in TRACK_PACKAGES.items():
        track_res: dict[str, bool] = {}
        for mod_name, display_name in pkgs:
            try:
                importlib.import_module(mod_name)
                track_res[display_name] = True
            except Exception:
                track_res[display_name] = False
        status[track] = track_res
    return status


def run_gpu_smoke_kernels(device_info: dict[str, Any]) -> dict[str, Any]:
    """在真实 GPU 上执行最小 BF16 / FP8 算子验证，排除架构未编译的假阳性。"""
    import torch

    res: dict[str, Any] = {
        "bf16_matmul_ok": False,
        "fp8_cast_ok": False,
        "error": None,
    }
    if not device_info["cuda_available"]:
        return res

    try:
        dtype = device_info["amp_dtype"]
        a = torch.randn((512, 512), device="cuda", dtype=dtype)
        b = torch.randn((512, 512), device="cuda", dtype=dtype)
        c = a @ b
        torch.cuda.synchronize()
        res["bf16_matmul_ok"] = bool(c.shape == (512, 512) and torch.isfinite(c).all().item())
    except Exception as exc:
        res["error"] = f"GPU 矩阵乘失败: {exc}"
        return res

    # Blackwell (sm_120) 原生支持 float8_e4m3fn；若无硬件支持则仅标记 False，不视作报错
    if device_info["fp8_supported"] and hasattr(torch, "float8_e4m3fn"):
        try:
            x = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
            x_fp8 = x.to(torch.float8_e4m3fn)
            _ = x_fp8.to(torch.bfloat16)
            torch.cuda.synchronize()
            res["fp8_cast_ok"] = True
        except Exception as exc:
            res["fp8_cast_ok"] = False
            res["fp8_note"] = str(exc)

    return res


def collect_report() -> dict[str, Any]:
    """汇总系统环境、GPU 算力探测、CUDA 版本诊断与包状态。"""
    report: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "is_wsl2": common_utils.is_wsl2(),
        "cwd": str(Path.cwd()),
        "cwd_on_windows_mnt": common_utils.is_windows_drvfs_path(Path.cwd()),
        "torch_installed": False,
        "device_info": {},
        "kernel_check": {},
        "blackwell_cuda_hint": None,
        "packages": check_packages(),
    }

    try:
        import torch  # noqa: F401

        report["torch_installed"] = True
        dev = common_utils.configure_blackwell_torch()
        # amp_dtype 为 torch.dtype 对象，转成字符串便于 JSON 序列化
        serializable_dev = {k: (str(v) if k == "amp_dtype" else v) for k, v in dev.items()}
        report["device_info"] = serializable_dev
        report["kernel_check"] = run_gpu_smoke_kernels(dev)

        cc = dev.get("compute_capability")
        cuda_ver = dev.get("cuda_version") or ""
        if cc == "12.0" and cuda_ver:
            parts = cuda_ver.split(".")
            if len(parts) >= 2 and (int(parts[0]), int(parts[1])) < (12, 8):
                report["blackwell_cuda_hint"] = (
                    f"检测到 Blackwell (sm_120) 但 PyTorch 编译 CUDA 版本为 {cuda_ver} (< 12.8)，"
                    "请重装 cu128+: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128"
                )
        if not dev["cuda_available"]:
            report["blackwell_cuda_hint"] = (
                "torch.cuda.is_available() 为 False：请检查 Windows NVIDIA 驱动、WSL2 nvidia-smi，"
                "或确认未误装 CPU 版 PyTorch。"
            )
    except ImportError:
        report["blackwell_cuda_hint"] = (
            "未安装 PyTorch！请先运行 bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh 安装 PyTorch cu128+。"
        )

    return report


def print_human_report(report: dict[str, Any]) -> None:
    """以清晰可读的表格格式打印体检结论。"""
    print("=" * 68)
    print("  Win10 WSL2 + RTX 5060 Ti 16GB 周末练手环境体检报告")
    print("=" * 68)
    print(f"Python       : {report['python_version']}")
    print(f"系统平台     : {report['platform']}")
    print(f"WSL2 环境    : {'是' if report['is_wsl2'] else '否（原生 Linux / 其他）'}")
    print(f"当前工作目录 : {report['cwd']}")
    if report["cwd_on_windows_mnt"]:
        print("  [提示] 当前目录在 /mnt/* Windows 盘符下，训练大图数据集时建议迁移到 ~/ 下（WSL2 原生盘）")

    print("-" * 68)
    if not report["torch_installed"]:
        print("[FAIL] PyTorch 未安装")
    else:
        d = report["device_info"]
        k = report["kernel_check"]
        print(f"PyTorch      : {d['torch_version']} (CUDA={d['cuda_version']})")
        print(f"GPU 可用性   : {'可用' if d['cuda_available'] else '不可用'}")
        if d["cuda_available"]:
            print(f"显卡型号     : {d['gpu_name']} ({d['total_vram_gb']} GB, CC={d['compute_capability']})")
            print(f"精度支持     : BF16={d['bf16_supported']}, FP8={d['fp8_supported']}, 默认AMP={d['amp_dtype_name']}")
            print(f"算子真跑测试 : AMP Matmul={'OK' if k.get('bf16_matmul_ok') else 'FAIL'} | FP8 Cast={'OK' if k.get('fp8_cast_ok') else 'N/A'}")
            if k.get("error"):
                print(f"[FAIL] {k['error']}")

    if report["blackwell_cuda_hint"]:
        print(f"[建议] {report['blackwell_cuda_hint']}")

    print("-" * 68)
    print("四大练手方向依赖状态:")
    for track, pkgs in report["packages"].items():
        missing = [name for name, ok in pkgs.items() if not ok]
        status_str = "全部就绪" if not missing else f"缺失: {', '.join(missing)}"
        mark = "[OK]" if not missing else "[WARN]"
        print(f"  {mark:6s} {track:<24s} -> {status_str}")
    print("=" * 68)


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 WSL2 Ubuntu 24.04 + RTX 5060 Ti 16GB 训练环境")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出体检结果")
    parser.add_argument("--require-gpu", action="store_true", help="若无可用 GPU 或算子测试失败则返回非 0 退出码")
    args = parser.parse_args()

    report = collect_report()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_human_report(report)

    if not report["torch_installed"]:
        return 1
    if args.require_gpu:
        dev = report["device_info"]
        ker = report["kernel_check"]
        if not dev.get("cuda_available") or not ker.get("bf16_matmul_ok"):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
