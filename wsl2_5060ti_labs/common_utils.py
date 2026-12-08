#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WSL2 + RTX 5060 Ti 16GB 周末实战专题共享工具模块。

收敛四个训练项目共用的设备探测、Blackwell 精度配置、WSL2 I/O 检查、
显存峰值监控与 JSONL 结构化日志能力，避免各个实验脚本重复实现底层样板代码。
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any


def is_wsl2() -> bool:
    """检测当前是否运行在 Windows WSL2 环境中。"""
    proc_version = Path("/proc/version")
    if not proc_version.is_file():
        return False
    try:
        text = proc_version.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False
    return "microsoft" in text or "wsl" in text


def is_windows_drvfs_path(path: str | Path) -> bool:
    """判断路径是否位于 WSL2 挂载的 Windows 盘符（/mnt/<盘符>/...）下。

    在 WSL2 中通过 /mnt/c 等 9P 协议访问 NTFS 文件系统时，小文件随机读取（如海量图片
    数据集或频繁 checkpoint）吞吐量会显著低于 WSL2 原生 ext4 文件系统。
    """
    resolved = Path(path).expanduser().resolve().as_posix()
    parts = resolved.split("/")
    # /mnt/<single_letter>/... 属于 Windows 挂载盘，/mnt/wsl 等内部挂载点除外
    return len(parts) >= 4 and parts[1] == "mnt" and len(parts[2]) == 1 and parts[2].isalpha()


def warn_if_windows_drvfs(path: str | Path, purpose: str = "数据/输出目录") -> bool:
    """若路径位于 WSL2 /mnt/<盘符> 下，打印性能提示并返回 True。"""
    if is_wsl2() and is_windows_drvfs_path(path):
        print(
            f"[WSL2 性能提示] {purpose} '{path}' 位于 Windows 挂载盘 (/mnt/*)。\n"
            "  跨 9P 文件系统读取大量小文件会明显拖慢 DataLoader 与模型保存速度；\n"
            "  正式训练建议将数据集和输出目录放到 WSL2 原生目录（例如 ~/datasets 与 ~/runs）。"
        )
        return True
    return False


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在并返回解析后的 Path 对象。"""
    p = Path(path).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_seed(seed: int = 42) -> None:
    """统一固定 Python、NumPy 与 PyTorch 的随机种子，保证实验可复现。"""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def configure_blackwell_torch(allow_tf32: bool = True) -> dict[str, Any]:
    """探测 PyTorch 设备能力并开启适合 RTX 5060 Ti (Blackwell sm_120) 的精度开关。

    返回字段可用于训练日志记录与脚本自动选择 BF16/FP16/FP32 混合精度分支。
    """
    import torch

    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": torch.cuda.is_available(),
        "device": "cpu",
        "gpu_name": "CPU",
        "compute_capability": None,
        "total_vram_gb": 0.0,
        "bf16_supported": False,
        "fp8_supported": False,
        "amp_dtype": torch.float32,
        "amp_dtype_name": "fp32",
    }

    if not torch.cuda.is_available():
        return info

    major, minor = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    bf16_ok = bool(major >= 8 and torch.cuda.is_bf16_supported())
    # Blackwell (sm_120) / Hopper / Ada 原生支持 float8_e4m3fn；仅作类型能力探测
    fp8_ok = hasattr(torch, "float8_e4m3fn") and ((major == 8 and minor >= 9) or major >= 9)

    if allow_tf32:
        # 在 Ampere/Blackwell Tensor Core 上启用 TF32 可加速 FP32 矩阵乘，同时保持训练稳定性
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    info.update(
        {
            "device": "cuda",
            "gpu_name": props.name,
            "compute_capability": f"{major}.{minor}",
            "total_vram_gb": round(props.total_memory / (1024**3), 2),
            "bf16_supported": bf16_ok,
            "fp8_supported": fp8_ok,
            "amp_dtype": amp_dtype,
            "amp_dtype_name": "bf16" if bf16_ok else "fp16",
        }
    )
    return info


def reset_peak_vram() -> None:
    """重置 CUDA 峰值显存计数器，便于分阶段统计显存占用。"""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
    except ImportError:
        pass


def get_vram_stats_mb() -> dict[str, float]:
    """获取当前和峰值显存占用（单位 MB），无 GPU 时全返回 0.0。"""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0, "total_mb": 0.0}
        props = torch.cuda.get_device_properties(0)
        mib = 1024.0 * 1024.0
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(0) / mib, 1),
            "reserved_mb": round(torch.cuda.memory_reserved(0) / mib, 1),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(0) / mib, 1),
            "total_mb": round(props.total_memory / mib, 1),
        }
    except ImportError:
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0, "total_mb": 0.0}


def format_oom_advice(task_name: str, suggestions: list[str] | None = None) -> str:
    """生成面向 16GB 显存环境的 OOM 诊断建议，避免只抛晦涩堆栈。"""
    defaults = [
        "1) 确认 Windows 宿主机桌面或浏览器未占满显存（可用 nvidia-smi 检查空载显存是否接近 15GB）",
        "2) 减小 batch size（如设为 1）并调大 gradient_accumulation_steps 保持等效批大小",
        "3) 缩短序列长度 / 图像分辨率（如 LLM 从 2048 降到 1024；FLUX 从 768 降到 512）",
        "4) 确认已开启 gradient_checkpointing 与 8-bit 优化器（AdamW8bit）",
    ]
    tips = suggestions or defaults
    return f"[OOM 诊断 - {task_name}] 16GB 显存触发上限，建议按顺序排查：\n  " + "\n  ".join(tips)


class MetricsLogger:
    """训练过程 JSONL 结构化日志记录器，便于周末实验对比超参与排查中断原因。"""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.start_ts = time.perf_counter()

    def log(self, step: int, metrics: dict[str, Any]) -> dict[str, Any]:
        """追加写入一条带时间戳与显存峰值的 JSON 记录。"""
        record = {
            "step": step,
            "elapsed_sec": round(time.perf_counter() - self.start_ts, 3),
            **get_vram_stats_mb(),
            **metrics,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def resolve_hf_endpoint(cli_endpoint: str | None) -> str | None:
    """解析可选的 Hugging Face 镜像地址。

    仅在用户显式通过命令行传入时设置 `HF_ENDPOINT` 给下游 huggingface_hub 使用，
    不在代码中暗自硬编码环境变量覆盖原有配置。
    """
    if cli_endpoint:
        cleaned = cli_endpoint.strip().rstrip("/")
        os.environ["HF_ENDPOINT"] = cleaned
        return cleaned
    return os.environ.get("HF_ENDPOINT")
