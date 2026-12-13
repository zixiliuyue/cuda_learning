#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sync_docs_catalog.py — 全仓文档元数据同步脚本（防漂移）

功能：
    自动扫描仓库内全部真实资产，生成可供 docs/index.html 在 file:// 协议下
    零跨域直接加载的 docs/data/catalog.js：
      1. 全部 dayXX_* 目录（标题、目标、文件构成、编译/运行命令、阶段与岗位归属）
      2. tests/ 单元测试统计、common/ 公共库与融合算子
      3. QingTian 算力调度平台（cmd / internal / web views / docs / 技术栈）
      4. Speed-Demon 三部曲（CUDA / Python / Go 目录与章节文件统计）
      5. docs/guides/ 下的踩坑指南、API 速查表、14 阶段自检清单

用法：
    python scripts/sync_docs_catalog.py          # 重新生成 docs/data/catalog.js
    python scripts/sync_docs_catalog.py --check  # 校验是否与当前仓库同步（用于 CI）
"""

from __future__ import annotations

import argparse
import datetime
import html as html_lib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_JS = ROOT / "docs" / "data" / "catalog.js"
OUT_GUIDES_JS = ROOT / "docs" / "data" / "guides_bundle.js"

EXCLUDED_DIRS = {
    ".git",
    "build",
    "build-nmake",
    "build_test",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".deploy_logs",
    "tmp",
    "dist",
    "out",
    "coverage",
}

STAGES = [
    {"id": 1, "part": 1, "name": "基础入门", "en": "CUDA Fundamentals", "days": [1, 5], "tag": "执行模型、内存层次、错误处理、设备基准", "gpu": "single"},
    {"id": 2, "part": 1, "name": "内存优化", "en": "Memory & Concurrency", "days": [6, 12], "tag": "共享内存、合并访问、占用率、归约、流、动态并行", "gpu": "single"},
    {"id": 3, "part": 1, "name": "算法实战", "en": "Parallel Algorithms", "days": [13, 20], "tag": "cuBLAS / cuFFT / 滤波 / 排序 / Scan / BFS / 蒙特卡洛", "gpu": "single"},
    {"id": 4, "part": 1, "name": "框架集成", "en": "Framework Integration", "days": [21, 26], "tag": "PyTorch / Numba / OpenCV / TensorRT / 多 GPU / AMP", "gpu": "single"},
    {"id": 5, "part": 1, "name": "综合项目", "en": "Capstone Projects", "days": [27, 30], "tag": "N-Body、光线追踪、推理引擎雏形、阶段总结", "gpu": "single"},
    {"id": 6, "part": 1, "name": "进阶专题", "en": "Advanced GPU Systems", "days": [31, 35], "tag": "Flash Attention、cuSPARSE、CUDA IPC、内存池、Nsight", "gpu": "single"},
    {"id": 7, "part": 1, "name": "Python 封装", "en": "Python Bindings", "days": [36, 38], "tag": "pybind11、ctypes、Cython 互操作工程实践", "gpu": "single"},
    {"id": 8, "part": 1, "name": "扩展实战", "en": "Production Extensions", "days": [39, 40], "tag": "NCCL AllReduce 与 PyTorch CUDA Extension 前反向", "gpu": "multi"},
    {"id": 9, "part": 2, "name": "现代算子编程 · Triton", "en": "Triton Kernels", "days": [41, 47], "tag": "Triton GEMM、Autotune、Fused 算子、FlashAttention", "gpu": "single"},
    {"id": 10, "part": 2, "name": "LLM 推理优化", "en": "LLM Inference Systems", "days": [48, 58], "tag": "KV Cache、PagedAttention、动态批处理、投机解码、迷你引擎", "gpu": "single"},
    {"id": 11, "part": 2, "name": "模型压缩与部署", "en": "Compression & Deployment", "days": [59, 66], "tag": "PTQ/QAT、GPTQ/AWQ、剪枝、蒸馏、TensorRT 深入与端侧", "gpu": "single"},
    {"id": 12, "part": 2, "name": "分布式训练", "en": "Distributed Training", "days": [67, 80], "tag": "DDP / ZeRO / TP / PP / SP / MoE / 3D 并行 / Megatron / FSDP", "gpu": "multi"},
    {"id": 13, "part": 2, "name": "通信·存储·工程化", "en": "Infra & Troubleshooting", "days": [81, 90], "tag": "Ring AllReduce、NVLink/RDMA、CUTLASS、Checkpoint、GDS、排错", "gpu": "theory"},
    {"id": 14, "part": 3, "name": "现代硬件与 AI 审阅补强", "en": "Modern HW & AI Review", "days": [91, 94], "tag": "Tensor Core WMMA+cp.async、CUDA Graph、排错靶场、原生 PagedAttention", "gpu": "single"},
]

PARTS = [
    {"id": 1, "name": "第一篇 · 通用 CUDA 基础与实战", "range": "Day 01–40", "desc": "C++ CUDA 与 Python 双版本齐备，夯实 GPU 执行模型、内存层次、并行算法与框架扩展。"},
    {"id": 2, "name": "第二篇 · AI Infra 专精路线", "range": "Day 41–90", "desc": "面向大模型推理、模型压缩部署、分布式训练与通信存储的五大工业级专题。"},
    {"id": 3, "name": "第三篇 · 现代硬件指令与 AI 审阅补强", "range": "Day 91–94", "desc": "补齐 Tensor Core 异步流水、CUDA Graph、AI 审阅排错与原生分页注意力 Kernel。"},
]

TRACKS = [
    {
        "id": "cuda-core",
        "name": "通用 CUDA 夯实",
        "short": "CUDA 核心",
        "desc": "从零掌握 GPU 编程模型、内存优化、经典算法、框架扩展与现代 Tensor Core 指令。",
        "stages": [1, 2, 3, 5, 6, 7, 8, 14],
        "extra": "配合 Speed-Demon-Cuda 反模式与决策树",
    },
    {
        "id": "llm-inference",
        "name": "LLM 推理优化工程师",
        "short": "LLM 推理",
        "desc": "直击大模型推理瓶颈：FlashAttention、Triton 融合算子、KV Cache、PagedAttention、CUDA Graph。",
        "stages": [2, 6, 9, 10, 14],
        "extra": "重点演练 Day 31/44/50/58/91/92/94",
    },
    {
        "id": "compression",
        "name": "模型压缩与端侧部署",
        "short": "压缩部署",
        "desc": "贯通 PTQ/QAT、GPTQ/AWQ/SmoothQuant、剪枝蒸馏到 TensorRT Engine/Plugin 全链路。",
        "stages": [4, 10, 11],
        "extra": "衔接 Day 24/26/53 与 Day 59–66",
    },
    {
        "id": "distributed",
        "name": "分布式训练与集群 Infra",
        "short": "分布式 & 集群",
        "desc": "打通 NCCL、DDP/ZeRO/TP/PP/MoE/FSDP、通信存储与 QingTian 算力调度平台。",
        "stages": [4, 8, 12, 13],
        "extra": "联动 QingTian 算力调度平台与 Speed-Demon (Go)",
    },
]

QINGTIAN_MODULE_DESC = {
    "agent": "GPU 节点数据面 Agent，负责心跳、设备采集、容器/命令执行与状态上报",
    "api": "HTTP REST API 路由、Handler、鉴权与请求校验中间件",
    "auth": "JWT 认证、RBAC 权限控制与 OIDC SSO 单点登录集成",
    "autoscaling": "节点弹性伸缩与闲置 GPU 节点自动回收策略",
    "bootstrap": "外部依赖（MongoDB / Redis / NSQ / MinIO）装配与生命周期初始化",
    "cache": "缓存、分布式锁、优先级队列接口（含内存与 Redis 双实现）",
    "config": "YAML 配置文件与环境变量覆盖加载器",
    "datamanager": "数据集与任务输入输出目录生命周期管理",
    "domain": "核心领域模型、项目/配额模型与任务有限状态机",
    "imagemanager": "容器镜像仓库管理与调度前置镜像校验",
    "k8s": "Kubernetes 客户端封装与 Volcano 批调度资源对接",
    "ledger": "GPU 资源账本原子扣减与调度失败回滚（防超卖核心）",
    "logger": "结构化日志封装",
    "logstream": "任务实时日志流式推送与 Web Terminal 会话通道",
    "metrics": "Prometheus 指标采集与暴露",
    "mq": "异步消息队列抽象层（内存测试实现 + NSQ 生产实现）",
    "notify": "告警与任务状态变更通知机制",
    "operator": "Kubernetes Operator 控制器（CRD 调谐与集群任务同步）",
    "repository": "持久化仓储抽象层（内存实现 + MongoDB 生产实现）",
    "scheduler": "两阶段调度引擎（Filter + Score）、节点污点/标签与分片调度",
    "service": "用户、项目、节点、任务、工作流与计量计费核心业务编排",
    "storage": "对象存储抽象层（内存实现 + MinIO 生产实现）",
    "tracing": "分布式链路追踪与请求上下文透传",
}

QINGTIAN_VIEW_DESC = {
    "Dashboard.vue": "集群算力总览、GPU 利用率与任务运行态势大盘",
    "Nodes.vue": "GPU 节点纳管、标签/污点管理、一键安装脚本与 Web Terminal",
    "Tasks.vue": "任务提交、状态监控、实时日志与模板管理",
    "Projects.vue": "多租户项目空间、配额与成员权限管理",
    "ScheduleManagement.vue": "周期调度、Cron 触发与分片调度管理",
    "WorkflowList.vue": "DAG 工作流列表与运行状态管理",
    "WorkflowEditor.vue": "基于 Vue Flow 的可视化 DAG 工作流编排器",
    "WorkflowRunDetail.vue": "工作流单次执行节点拓扑、日志与诊断详情",
    "Metering.vue": "算力计量统计与资源账单视图",
    "Login.vue": "本地账户与 OIDC SSO 登录入口",
    "Register.vue": "新用户注册页面",
    "Layout.vue": "控制台全局导航骨架与中英文国际化切换",
}

WSL2_LAB_META = {
    "01_llm_text_finetune": {
        "badge": "微调专题 A · 文本",
        "title": "大模型文本输出微调（SFT / QLoRA / DPO / GRPO / VLM）",
        "summary": "覆盖 0.5B~1.5B 全量 SFT、7B~14B 4-bit QLoRA、DPO 偏好对齐、GRPO 推理强化、Qwen2.5-VL 图文→文本及 LLaMA-Factory 配置。",
        "quickCmd": "python wsl2_5060ti_labs/01_llm_text_finetune/train_sft_qlora.py --mode qlora --smoke-test",
    },
    "02_image_gen_finetune": {
        "badge": "微调专题 B · 生图",
        "title": "大模型图片生成微调（SD1.5 / SDXL / FLUX.1 LoRA）",
        "summary": "独立生图定制专题：两阶段编码缓存卸载 + 4-bit NF4 FLUX、定时出图预览、同种子 Base vs LoRA 对比网格与 ComfyUI 指南。",
        "quickCmd": "python wsl2_5060ti_labs/02_image_gen_finetune/train_image_lora.py --mode smoke --sample-every 3",
    },
    "03_scratch_nanogpt_cuda": {
        "badge": "手搓与算子",
        "title": "从零手搓现代 Mini-GPT 与 Triton 融合算子",
        "summary": "手写 RoPE + GQA + SwiGLU + KV Cache（smoke/tiny/small/medium 四档），并对比 Triton Fused RMSNorm 与 PyTorch 原生实现。",
        "quickCmd": "python wsl2_5060ti_labs/03_scratch_nanogpt_cuda/train_scratch.py --preset smoke",
    },
    "04_audio_whisper_lora": {
        "badge": "语音识别与合成",
        "title": "Whisper 语音识别 + SpeechT5 轻量 TTS 微调",
        "summary": "补齐语音方向 ASR（Whisper LoRA）与 TTS（SpeechT5 + HiFi-GAN）双链路，另附 CosyVoice / GPT-SoVITS 16GB 中文克隆选型。",
        "quickCmd": "python wsl2_5060ti_labs/04_audio_whisper_lora/train_tts_speecht5.py --smoke-test",
    },
    "05_cv_resnet_vit_yolo": {
        "badge": "传统 DL 与 CV",
        "title": "ResNet / ViT 图像分类与 YOLO11 目标检测",
        "summary": "包含 BF16 AMP + torch.compile 图像分类对比（CIFAR-10/合成纹理）以及 Ultralytics YOLO11 几何框检测闭环。",
        "quickCmd": "python wsl2_5060ti_labs/05_cv_resnet_vit_yolo/train_yolo_detect.py --smoke-test",
    },
}

COMMON_DESC = {
    "cuda_utils.h": "CUDA 错误检查宏 (CUDA_SAFE_CALL / CHECK_KERNEL_ERROR) 与 CUDA 12/13 跨版本设备查询",
    "timer.h": "基于 CUDA Event 的 GpuTimer 与基于单调时钟的 CpuTimer 计时封装",
    "math_utils.h": "向量/矩阵初始化、误差校验与浮点对比工具",
    "platform.h": "Windows / Linux / macOS 跨平台编译宏封装",
    "softmax_kernel.cuh": "高频算子：在线/Warp 规约 Softmax 前向 Kernel（Header-only）",
    "layer_norm_kernel.cuh": "高频算子：Layer Normalization 前向 Kernel（Header-only）",
    "gelu_kernel.cuh": "高频算子：GELU 激活函数（精确版 + Tanh 近似版）",
    "dropout_kernel.cuh": "高频算子：cuRAND 掩码 Dropout Kernel",
    "demo.cu": "公共算子库独立编译验收 Demo（接入 build_all.py）",
}

SPEED_DEMON_PROJECTS = [
    {
        "dir": "Speed-Demon-Cuda",
        "id": "cuda",
        "lang": "CUDA / C++",
        "title": "Speed-Demon-Cuda",
        "subtitle": "CUDA 加速学习与性能调优手册",
        "accent": "cuda",
        "desc": "围绕 GPU 理论、实战优化、内存层次、并发流、反模式库、基准测试与性能排障决策树的专题指南。",
    },
    {
        "dir": "Speed-Demon-Python",
        "id": "python",
        "lang": "Python",
        "title": "Speed-Demon-Python",
        "subtitle": "Python 性能优化实战全指南",
        "accent": "python",
        "desc": "覆盖 GIL 与内存模型、Profiling、NumPy/Numba 加速、并发、21 个反模式案例、压测、可观测与排障决策树。",
    },
    {
        "dir": "Speed-Demon",
        "id": "go",
        "lang": "Go",
        "title": "Speed-Demon (Go)",
        "subtitle": "Go 性能分析、调优与面试全指南",
        "accent": "go",
        "desc": "覆盖 pprof、逃逸分析、GMP 调度器、GC 三色标记、并发优化、业务场景调优、大厂真题与生产排障决策树。",
    },
]

CHAPTER_LABELS = {
    "01_theory": "核心理论",
    "02_practice": "实操入门",
    "03_optimization": "性能优化",
    "03_projects": "综合实战",
    "04_memory": "内存管理",
    "04_acceleration": "加速引擎",
    "04_interview": "面试方法论",
    "05_concurrent": "并发与流",
    "05_full_case": "端到端案例",
    "06_full_case": "完整案例",
    "06_business": "业务场景优化",
    "06_loadtest": "压力测试",
    "07_interview": "面试指南",
    "07_observability": "可观测性",
    "08_benchmarks": "基准测试",
    "08_concurrent_optimization": "并发深度优化",
    "09_anti_patterns": "反模式警报库",
    "09_business": "业务场景调优",
    "10_decision_tree": "排障决策树",
    "10_full_case": "完整对比案例",
    "10_interview_questions": "大厂面试真题",
    "11_escape_analysis": "逃逸分析专题",
    "11_loadtest": "压测实战",
    "12_interview_follow_up": "面试深挖追问",
    "12_observability": "可观测性集成",
    "13_pitfalls_library": "经典踩坑库",
    "13_daily_checklist": "日常优化清单",
    "14_daily_checklist": "日常自检清单",
    "14_decision_tree": "排障决策树",
    "15_interview_simulation": "模拟面试",
    "16_real_world_interviews": "真实面经复盘",
    "17_decision_tree": "生产排障决策树",
    "common": "公共辅助工具",
}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def strip_md(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def find_stage(day_num: int) -> dict[str, Any]:
    for s in STAGES:
        if s["days"][0] <= day_num <= s["days"][1]:
            return s
    return STAGES[-1]


def tracks_for_day(day_num: int, stage_id: int) -> list[str]:
    result = [t["id"] for t in TRACKS if stage_id in t["stages"]]
    # Specific high-signal day highlights
    if day_num in (24, 26, 53) and "compression" not in result:
        result.append("compression")
    if day_num in (25, 39) and "distributed" not in result:
        result.append("distributed")
    if day_num in (31, 44, 50, 91, 92, 94) and "llm-inference" not in result:
        result.append("llm-inference")
    return result


def parse_slide_meta(html_path: Path, day_dir: Path) -> dict[str, Any]:
    """提取每日交互式幻灯片的标题与各页章节名，供门户抽屉与 Ctrl+K 检索使用。"""
    raw = read_text(html_path)
    title = html_path.stem
    # 优先读取 body data-title（与顶栏显示一致），回退到 <title> 标签
    bm = re.search(r'<body[^>]*\bdata-title=["\']([^"\']+)["\']', raw, flags=re.IGNORECASE)
    if bm:
        title = html_lib.unescape(bm.group(1).strip())
    else:
        tm = re.search(r"<title>(.*?)</title>", raw, flags=re.IGNORECASE | re.DOTALL)
        if tm:
            title = re.sub(r"\s*[-—|]\s*交互式演示.*$", "", html_lib.unescape(tm.group(1)).strip())

    # 抽取每页 <section class="slide" data-title="..."> 以便门户直接列出页目录并支持跳转 #slide=N
    sections: list[str] = []
    for sm in re.finditer(r'<section[^>]*class=["\'][^"\']*\bslide\b[^"\']*["\'][^>]*>', raw, flags=re.IGNORECASE):
        tag = sm.group(0)
        dm = re.search(r'data-title=["\']([^"\']+)["\']', tag, flags=re.IGNORECASE)
        if dm:
            sections.append(html_lib.unescape(dm.group(1).strip()))

    rel = html_path.relative_to(day_dir).as_posix()
    return {
        "name": html_path.name,
        "title": title,
        "path": f"{day_dir.name}/{rel}",
        "slideCount": len(sections),
        "sections": sections,
    }


def parse_diagram_meta(img_path: Path, day_dir: Path) -> dict[str, Any]:
    """提取静态架构图（SVG/PNG）的标题与相对路径，用于在门户内直接缩略预览。"""
    title = img_path.stem.replace("_", " ").replace("-", " ")
    ext = img_path.suffix.lower().lstrip(".")
    if ext == "svg":
        # 优先从 SVG 内 <title> 或 class="title" 的 <text> 中提取中文图题
        try:
            root = ET.fromstring(read_text(img_path))
            for elem in root.iter():
                tag_name = elem.tag.split("}")[-1]
                if tag_name == "title" and elem.text and elem.text.strip():
                    title = elem.text.strip()
                    break
                if tag_name == "text" and "title" in (elem.attrib.get("class") or "").split() and elem.text and elem.text.strip():
                    title = elem.text.strip()
                    break
        except ET.ParseError:
            pass
    rel = img_path.relative_to(day_dir).as_posix()
    return {
        "name": img_path.name,
        "title": title,
        "path": f"{day_dir.name}/{rel}",
        "ext": ext,
    }


def parse_day(day_dir: Path) -> dict[str, Any]:
    m = re.match(r"day(\d+)_(.+)", day_dir.name)
    if not m:
        raise ValueError(f"Unexpected day folder name: {day_dir.name}")
    day_num = int(m.group(1))
    slug = m.group(2)
    stage = find_stage(day_num)

    readme_path = day_dir / "README.md"
    title = slug.replace("_", " ").title()
    summary = ""
    objectives: list[str] = []

    if readme_path.exists():
        content = read_text(readme_path)
        lines = content.splitlines()
        for line in lines:
            if line.startswith("# "):
                raw = line[2:].strip()
                raw = re.sub(r"^Day\s*\d+\s*[:：\-—]*\s*", "", raw, flags=re.IGNORECASE)
                if raw:
                    title = strip_md(raw)
                break

        # Extract blockquote intro if present before second heading
        quote_lines = []
        for line in lines[1:25]:
            if line.startswith("## "):
                break
            if line.startswith(">"):
                q = line.lstrip(">").strip()
                if q and not q.startswith("注意"):
                    quote_lines.append(strip_md(q))
        if quote_lines:
            summary = " ".join(quote_lines)

        # Extract 学习目标 bullets
        in_obj = False
        for line in lines:
            if re.match(r"^##\s+.*学习目标", line):
                in_obj = True
                continue
            if in_obj and line.startswith("## "):
                break
            if in_obj:
                bm = re.match(r"^\s*(?:\d+\.|-|\*)\s+(.+)$", line)
                if bm:
                    objectives.append(strip_md(bm.group(1)))
                if len(objectives) >= 5:
                    break

        if not summary and objectives:
            summary = objectives[0]

    # Collect clean relative files inside day dir
    cu_files: list[str] = []
    py_files: list[str] = []
    key_files: list[str] = []
    for cur_root, dirs, files in os.walk(day_dir):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS and not d.startswith("."))
        for fname in sorted(files):
            fpath = Path(cur_root) / fname
            rel = fpath.relative_to(day_dir).as_posix()
            if fname.endswith((".cu", ".cuh")):
                cu_files.append(rel)
            elif fname.endswith(".py"):
                py_files.append(rel)
            if fname.endswith((".cu", ".cuh", ".py", ".h", ".hpp", ".md", ".bat", ".sh")) or fname == "CMakeLists.txt":
                key_files.append(rel)

    has_cuda = len(cu_files) > 0
    has_python = len(py_files) > 0
    has_nmake = (day_dir / "build_nmake.bat").exists()
    has_build_bat = (day_dir / "build.bat").exists()

    run_cmds: list[dict[str, str]] = []
    if has_cuda and has_nmake:
        run_cmds.append({"label": "NMake 编译 (Windows)", "cmd": f"cd {day_dir.name}; .\\build_nmake.bat"})
    elif has_cuda and has_build_bat:
        run_cmds.append({"label": "MSVC/CMake 编译", "cmd": f"cd {day_dir.name}; .\\build.bat"})
    if py_files:
        primary_py = next((p for p in py_files if p.startswith("python/")), py_files[0])
        run_cmds.append({"label": "运行 Python 版本", "cmd": f"python {day_dir.name}/{primary_py}"})

    gpu_req = stage["gpu"]
    if day_num in (25, 39):
        gpu_req = "multi"
    elif day_num in (82, 86, 89):
        gpu_req = "theory"

    # Detect standalone deep-dive topic guide (CUDA-*.md) inside day dir
    topic_doc = None
    topic_candidates = sorted(day_dir.glob("CUDA-*.md"))
    if topic_candidates:
        td = topic_candidates[0]
        td_title = td.stem
        for line in read_text(td).splitlines():
            if line.startswith("# "):
                td_title = strip_md(line[2:])
                break
        is_anchor = td.name.startswith("CUDA-专题") or td.name == "CUDA-GPU架构核心概念问答总结.md"
        topic_doc = {
            "name": td.name,
            "title": td_title,
            "path": f"{day_dir.name}/{td.name}",
            "isAnchor": is_anchor,
        }

    # 扫描每日交互式 Slides HTML（兼容根目录与 assets/ 两种存放位置）及静态架构图
    slide_candidates = sorted(
        list(day_dir.glob("*_slides.html")) + list((day_dir / "assets").glob("*_slides.html")),
        key=lambda p: p.as_posix().lower(),
    )
    slides = [parse_slide_meta(sp, day_dir) for sp in slide_candidates]

    diagrams: list[dict[str, Any]] = []
    assets_dir = day_dir / "assets"
    if assets_dir.is_dir():
        img_candidates = sorted(
            [p for p in assets_dir.iterdir() if p.is_file() and p.suffix.lower() in (".svg", ".png")],
            key=lambda p: p.name.lower(),
        )
        diagrams = [parse_diagram_meta(ip, day_dir) for ip in img_candidates]

    return {
        "day": day_num,
        "code": f"DAY {day_num:02d}",
        "dir": day_dir.name,
        "title": title,
        "summary": summary[:160] + ("…" if len(summary) > 160 else ""),
        "objectives": objectives[:4],
        "stage": stage["id"],
        "part": stage["part"],
        "hasCuda": has_cuda,
        "hasPython": has_python,
        "hasNmake": has_nmake,
        "gpuReq": gpu_req,
        "tracks": tracks_for_day(day_num, stage["id"]),
        "topicDoc": topic_doc,
        "slides": slides,
        "diagrams": diagrams,
        "cuFiles": cu_files,
        "pyFiles": py_files,
        "files": key_files[:14],
        "commands": run_cmds,
    }


def scan_tests() -> dict[str, Any]:
    test_dir = ROOT / "tests"
    files = []
    total_cases = 0
    if test_dir.exists():
        for f in sorted(test_dir.glob("test_*.py")):
            txt = read_text(f)
            cnt = len(re.findall(r"^\s*def test_", txt, flags=re.MULTILINE))
            total_cases += cnt
            files.append({"name": f.name, "path": f"tests/{f.name}", "cases": cnt})
    return {"fileCount": len(files), "caseCount": total_cases, "files": files}


def scan_common() -> dict[str, Any]:
    headers = []
    kernels = []
    inc_dir = ROOT / "common" / "include"
    if inc_dir.exists():
        for f in sorted(inc_dir.glob("*.h")):
            headers.append({
                "name": f.name,
                "path": f"common/include/{f.name}",
                "desc": COMMON_DESC.get(f.name, "CUDA 公共头文件"),
            })
    k_dir = ROOT / "common" / "cuda_kernels"
    if k_dir.exists():
        for f in sorted(list(k_dir.glob("*.cuh")) + list(k_dir.glob("*.cu"))):
            kernels.append({
                "name": f.name,
                "path": f"common/cuda_kernels/{f.name}",
                "desc": COMMON_DESC.get(f.name, "高频可复用 CUDA 算子"),
            })
    return {"headers": headers, "kernels": kernels}


def scan_qingtian() -> dict[str, Any]:
    qt = ROOT / "QingTian"
    cmds = sorted(d.name for d in (qt / "cmd").iterdir() if d.is_dir()) if (qt / "cmd").exists() else []
    internals = []
    if (qt / "internal").exists():
        for d in sorted(p for p in (qt / "internal").iterdir() if p.is_dir()):
            go_files = len(list(d.rglob("*.go")))
            internals.append({
                "name": d.name,
                "path": f"QingTian/internal/{d.name}",
                "files": go_files,
                "desc": QINGTIAN_MODULE_DESC.get(d.name, "平台核心模块"),
            })

    views = []
    views_dir = qt / "web" / "src" / "views"
    if views_dir.exists():
        for f in sorted(views_dir.rglob("*.vue")):
            views.append({
                "name": f.name,
                "path": f"QingTian/web/src/views/{f.relative_to(views_dir).as_posix()}",
                "desc": QINGTIAN_VIEW_DESC.get(f.name, "前端控制台视图"),
            })

    docs = []
    docs_dir = qt / "docs"
    if docs_dir.exists():
        for f in sorted(docs_dir.glob("*.md")):
            txt = read_text(f)
            h1 = f.stem
            for line in txt.splitlines():
                if line.startswith("# "):
                    h1 = strip_md(line[2:])
                    break
            docs.append({"name": f.name, "title": h1, "path": f"QingTian/docs/{f.name}"})

    go_version = "1.26"
    go_mod = qt / "go.mod"
    direct_deps = 0
    if go_mod.exists():
        mod_txt = read_text(go_mod)
        vm = re.search(r"^go\s+([\d.]+)", mod_txt, flags=re.MULTILINE)
        if vm:
            go_version = vm.group(1)
        for line in mod_txt.splitlines():
            s = line.strip()
            if s and not s.startswith(("//", "module", "go ", "toolchain", "require", ")")) and "// indirect" not in s:
                direct_deps += 1

    return {
        "name": "QingTian（擎天）GPU 算力调度平台",
        "path": "QingTian",
        "readme": "QingTian/README.md",
        "goVersion": go_version,
        "directGoDeps": direct_deps,
        "cmds": cmds,
        "internals": internals,
        "views": views,
        "docs": docs,
        "stack": [
            {"layer": "后端 & Agent", "tech": f"Go {go_version} · gRPC/HTTP · Controller-Runtime · Volcano"},
            {"layer": "前端控制台", "tech": "Vue 3.5 · Vite 5 · Pinia · Arco Design · Vue Flow · vue-i18n"},
            {"layer": "数据与消息", "tech": "MongoDB（元数据）· Redis（队列/锁/心跳）· NSQ · MinIO"},
            {"layer": "安全与可观测", "tech": "JWT + RBAC · OIDC SSO · Prometheus · Tracing · CI 漏洞扫描"},
        ],
        "highlights": [
            {"title": "两阶段调度 + 分片调度", "desc": "Filter + Score 节点优选，支持标签/污点亲和、Cron 周期与分片任务。"},
            {"title": "GPU 账本防超卖", "desc": "资源账本原子扣减与失败回滚，任务状态机以 MongoDB 为单一真相源。"},
            {"title": "Kubernetes Operator", "desc": "内置 cmd/operator 与 Volcano 批调度对接，打通云原生 GPU 集群。"},
            {"title": "可视化 DAG 工作流", "desc": "Vue Flow 拖拽编排多节点工作流，支持单次运行拓扑与日志诊断。"},
            {"title": "Web Terminal & 实时日志", "desc": "内置 logstream 与节点终端能力，降低集群排错与运维门槛。"},
            {"title": "弹性回收与计量计费", "desc": "支持闲置 GPU 节点自动回收（autoscaling）与租户资源计量（Metering）。"},
        ],
        "commands": [
            {"label": "后端编译", "cmd": "cd QingTian; go build ./..."},
            {"label": "后端单测 (含竞态检测)", "cmd": "cd QingTian; go test -race ./..."},
            {"label": "前端开发模式", "cmd": "cd QingTian/web; npm install; npm run dev"},
            {"label": "全量密钥安全扫描", "cmd": "bash QingTian/scripts/check-secrets.sh --all"},
        ],
    }


def scan_wsl2_labs() -> dict[str, Any]:
    """扫描 wsl2_5060ti_labs 专题下的五大练手项目、环境脚本与配置模板。"""
    labs_root = ROOT / "wsl2_5060ti_labs"
    topics: list[dict[str, Any]] = []
    if labs_root.is_dir():
        for subdir in sorted(p for p in labs_root.iterdir() if p.is_dir() and re.match(r"^\d+_", p.name)):
            meta = WSL2_LAB_META.get(subdir.name, {})
            scripts = sorted(
                f.relative_to(subdir).as_posix()
                for f in subdir.rglob("*.py")
                if not any(part in EXCLUDED_DIRS for part in f.parts)
            )
            configs = sorted(
                f.relative_to(subdir).as_posix()
                for f in subdir.rglob("*")
                if f.is_file()
                and f.suffix.lower() in (".yaml", ".yml", ".jsonl", ".json", ".txt")
                and not any(part in EXCLUDED_DIRS for part in f.parts)
            )
            topics.append({
                "id": subdir.name,
                "dir": f"wsl2_5060ti_labs/{subdir.name}",
                "badge": meta.get("badge", "实战专题"),
                "title": meta.get("title", subdir.name),
                "summary": meta.get("summary", ""),
                "readme": f"wsl2_5060ti_labs/{subdir.name}/README.md",
                "scripts": scripts,
                "configs": configs,
                "quickCmd": meta.get("quickCmd", ""),
            })
    return {
        "name": "Win10 WSL2 (Ubuntu 24.04) + RTX 5060 Ti 16GB 周末实战专题",
        "path": "wsl2_5060ti_labs",
        "readme": "wsl2_5060ti_labs/README.md",
        "envScript": "wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh",
        "checkScript": "wsl2_5060ti_labs/env/check_5060ti_env.py",
        "smokeRunner": "wsl2_5060ti_labs/run_all_smoke_tests.py",
        "commands": [
            {"label": "Ubuntu 24.04 一键建环境 (cu128+)", "cmd": "bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile all --hf-mirror https://hf-mirror.com"},
            {"label": "RTX 5060 Ti 算力与依赖体检", "cmd": "python wsl2_5060ti_labs/env/check_5060ti_env.py --require-gpu"},
            {"label": "五大专题全量离线冒烟闭环", "cmd": "python wsl2_5060ti_labs/run_all_smoke_tests.py --require-gpu"},
        ],
        "topics": topics,
    }


def scan_speed_demon() -> list[dict[str, Any]]:
    projects = []
    for meta in SPEED_DEMON_PROJECTS:
        pdir = ROOT / meta["dir"]
        chapters = []
        total_files = 0
        total_md = 0
        if pdir.exists():
            for d in sorted(x for x in pdir.iterdir() if x.is_dir() and x.name not in EXCLUDED_DIRS and not x.name.startswith(".")):
                all_files = [
                    f for f in d.rglob("*")
                    if f.is_file() and not any(part in EXCLUDED_DIRS for part in f.parts)
                ]
                # Git 不跟踪空目录，跳过空目录并使用不区分大小写的 posix 排序，消除 Windows/Linux 跨平台漂移
                if not all_files:
                    continue
                md_files = [f for f in all_files if f.suffix == ".md"]
                code_files = [f for f in all_files if f.suffix in (".cu", ".cuh", ".cpp", ".h", ".py", ".go")]
                total_files += len(all_files)
                total_md += len(md_files)
                sample_items = [
                    f.relative_to(pdir).as_posix()
                    for f in sorted(all_files, key=lambda p: p.relative_to(pdir).as_posix().lower())[:6]
                ]
                chapters.append({
                    "dir": d.name,
                    "label": CHAPTER_LABELS.get(d.name, d.name),
                    "path": f"{meta['dir']}/{d.name}",
                    "fileCount": len(all_files),
                    "mdCount": len(md_files),
                    "codeCount": len(code_files),
                    "samples": sample_items,
                })
        projects.append({
            **meta,
            "readme": f"{meta['dir']}/README.md",
            "chapterCount": len(chapters),
            "totalFiles": total_files,
            "totalMd": total_md,
            "chapters": chapters,
        })
    return projects


def parse_pitfalls() -> list[dict[str, Any]]:
    path = ROOT / "docs" / "guides" / "COMMON_PITFALLS.md"
    if not path.exists():
        return []
    text = read_text(path)
    items: list[dict[str, Any]] = []
    category = ""
    current: dict[str, Any] | None = None
    field: str | None = None

    for line in text.splitlines():
        hm2 = re.match(r"^##\s+[一二三四五六七八九十]+、(.+)$", line)
        if hm2:
            category = hm2.group(1).strip()
            continue
        hm3 = re.match(r"^###\s+(\d+\.\d+)\s+(.+)$", line)
        if hm3:
            if current:
                items.append(current)
            current = {
                "id": hm3.group(1),
                "category": category,
                "title": strip_md(hm3.group(2)),
                "problem": "",
                "cause": "",
                "solution": "",
                "ref": "",
            }
            field = None
            continue
        if not current:
            continue
        fm = re.match(r"^-\s+\*\*(问题|原因|解决方案|参考代码/文件)\*\*[：:]\s*(.*)$", line)
        if fm:
            key_map = {"问题": "problem", "原因": "cause", "解决方案": "solution", "参考代码/文件": "ref"}
            field = key_map[fm.group(1)]
            val = fm.group(2).strip()
            if val:
                current[field] = strip_md(val)
        elif field and line.strip() and not line.strip().startswith("```"):
            # Append concise first line for multi-line bullet if empty
            if not current[field]:
                current[field] = strip_md(line.strip().lstrip("1234567890.-* "))

    if current:
        items.append(current)
    return items


def parse_cheatsheet() -> list[dict[str, Any]]:
    path = ROOT / "docs" / "guides" / "CHEATSHEET.md"
    if not path.exists():
        return []
    text = read_text(path)
    sections: list[dict[str, Any]] = []
    cur_title = ""
    cur_lines: list[str] = []

    def flush() -> None:
        if not cur_title:
            return
        body = "\n".join(cur_lines).strip()
        # Extract code blocks & summary lines
        code_blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", body, flags=re.DOTALL)
        table_rows = [
            [c.strip() for c in ln.strip("|").split("|")]
            for ln in cur_lines
            if ln.strip().startswith("|") and not re.match(r"^\|[\s\-:|]+\|$", ln.strip())
        ]
        sections.append({
            "title": cur_title,
            "snippets": [cb.strip() for cb in code_blocks[:2]],
            "table": table_rows[:8],
        })

    for line in text.splitlines():
        hm2 = re.match(r"^##\s+(.+)$", line)
        if hm2:
            flush()
            cur_title = strip_md(hm2.group(1))
            cur_lines = []
        elif cur_title:
            cur_lines.append(line)
    flush()
    return sections


def parse_checklists() -> list[dict[str, Any]]:
    path = ROOT / "docs" / "guides" / "STAGE_CHECKLISTS.md"
    if not path.exists():
        return []
    text = read_text(path)
    groups: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    idx = 0
    for line in text.splitlines():
        hm2 = re.match(r"^##\s+(.+)$", line)
        if hm2:
            if cur:
                groups.append(cur)
            idx += 1
            cur = {"stageId": idx, "title": strip_md(hm2.group(1)), "items": [], "criteria": ""}
            continue
        if not cur:
            continue
        cm = re.match(r"^-\s+\[[ xX]\]\s+(.+)$", line)
        if cm:
            cur["items"].append(strip_md(cm.group(1)))
            continue
        pm = re.match(r"^\*\*通过标准\*\*[：:]\s*(.+)$", line)
        if pm:
            cur["criteria"] = strip_md(pm.group(1))
    if cur:
        groups.append(cur)
    return groups


def build_catalog() -> dict[str, Any]:
    day_dirs = sorted(
        (d for d in ROOT.iterdir() if d.is_dir() and re.match(r"^day\d+_", d.name)),
        key=lambda p: int(re.match(r"^day(\d+)_", p.name).group(1)),
    )
    days = [parse_day(d) for d in day_dirs]
    tests = scan_tests()
    common = scan_common()
    qingtian = scan_qingtian()
    wsl2_labs = scan_wsl2_labs()
    speed_demon = scan_speed_demon()
    pitfalls = parse_pitfalls()
    cheatsheet = parse_cheatsheet()
    checklists = parse_checklists()

    cuda_days = sum(1 for d in days if d["hasCuda"])
    py_days = sum(1 for d in days if d["hasPython"])
    nmake_days = sum(1 for d in days if d["hasNmake"])
    topic_docs = sum(1 for d in days if d.get("topicDoc"))
    anchor_docs = sum(1 for d in days if d.get("topicDoc") and d["topicDoc"].get("isAnchor"))
    slides_count = sum(len(d.get("slides", [])) for d in days)
    slides_pages = sum(s.get("slideCount", 0) for d in days for s in d.get("slides", []))
    diagrams_count = sum(len(d.get("diagrams", [])) for d in days)

    guides = [
        {"name": "CUDA 基础 40 天大纲", "path": "docs/guides/CURRICULUM_01_40.md", "desc": "Day 01–40 通用 CUDA 基础、阶段承接与每日实战目标"},
        {"name": "AI Infra 进阶与补强大纲", "path": "docs/guides/CURRICULUM_41_94.md", "desc": "Day 41–94 Triton / LLM 推理 / 压缩部署 / 分布式训练 / 现代硬件补强"},
        {"name": "14 阶段自检清单", "path": "docs/guides/STAGE_CHECKLISTS.md", "desc": "覆盖全部 94 天、14 个阶段的可验证能力清单与通过标准"},
        {"name": "CUDA API 速查表", "path": "docs/guides/CHEATSHEET.md", "desc": "Kernel 启动、内存、同步、错误检查、流与 Warp 原语一页速查"},
        {"name": "新手常见踩坑指南", "path": "docs/guides/COMMON_PITFALLS.md", "desc": "五大类 21 个高频报错与调优坑位（问题→原因→方案→源码位置）"},
        {"name": "依赖清单与许可合规", "path": "docs/compliance/DEPENDENCIES.md", "desc": "Go / npm / Python 全栈依赖许可证盘点（全宽松 MIT/Apache/BSD）"},
        {"name": "开源合规审计报告", "path": "docs/compliance/COMPLIANCE_REPORT.md", "desc": "密钥扫描、安全配置、CI 门禁与开源发布合规基线"},
    ]

    return {
        "meta": {
            "projectName": "CUDA & AI Infra 工程知识库",
            # 固定仓库规范名而非 ROOT.name，防止 git worktree 或 CI 不同检出目录导致 --check 误报漂移
            "repoPath": "cuda_learning",
            "generatedDate": datetime.date.today().isoformat(),
            "targetHardware": "NVIDIA RTX 5060 Ti 16GB (Blackwell · sm_120)",
            "cudaSupport": "CUDA 12.8 ~ 13.x（已在 CUDA 13.1 + VS 2022 实测）",
            "platforms": "Windows 11 (NMake / CMake) · WSL2 / Linux · macOS (Python)",
            "ciJobs": ["敏感信息扫描 (check-secrets + Gitleaks)", "QingTian Go 1.26 构建/竞态测试/govulncheck", "QingTian Vue3 前端构建/npm audit"],
        },
        "stats": {
            "totalDays": len(days),
            "totalStages": len(STAGES),
            "cudaDays": cuda_days,
            "pythonDays": py_days,
            "nmakeDays": nmake_days,
            "topicDocs": topic_docs,
            "anchorDocs": anchor_docs,
            "slidesCount": slides_count,
            "slidesPages": slides_pages,
            "diagramsCount": diagrams_count,
            "testFiles": tests["fileCount"],
            "testCases": tests["caseCount"],
            "commonKernels": len([k for k in common["kernels"] if k["name"].endswith(".cuh")]),
            "commonHeaders": len(common["headers"]),
            "pitfallCount": len(pitfalls),
            "qingtianModules": len(qingtian["internals"]),
            "qingtianViews": len(qingtian["views"]),
            "wsl2LabTopics": len(wsl2_labs["topics"]),
            "wsl2LabScripts": sum(len(t["scripts"]) for t in wsl2_labs["topics"]),
            "speedDemonRepos": len(speed_demon),
            "speedDemonFiles": sum(p["totalFiles"] for p in speed_demon),
        },
        "parts": PARTS,
        "stages": STAGES,
        "tracks": TRACKS,
        "days": days,
        "common": common,
        "tests": tests,
        "qingtian": qingtian,
        "wsl2Labs": wsl2_labs,
        "speedDemon": speed_demon,
        "pitfalls": pitfalls,
        "cheatsheet": cheatsheet,
        "checklists": checklists,
        "guides": guides,
    }


def build_guides_bundle() -> dict[str, dict[str, str]]:
    """打包仓库总览与 docs/ 下全部 Markdown 指南，支持 file:// 离线门户直接图文渲染。"""
    targets = [
        ROOT / "README.md",
        *sorted((ROOT / "docs" / "guides").glob("*.md"), key=lambda p: p.name.lower()),
        *sorted((ROOT / "docs" / "compliance").glob("*.md"), key=lambda p: p.name.lower()),
        ROOT / "wsl2_5060ti_labs" / "README.md",
        *sorted((ROOT / "wsl2_5060ti_labs").glob("*/README.md"), key=lambda p: p.as_posix().lower()),
        ROOT / "wsl2_5060ti_labs" / "01_llm_text_finetune" / "llamafactory" / "README.md",
    ]
    bundle: dict[str, dict[str, str]] = {}
    for p in targets:
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        txt = read_text(p)
        title = p.stem
        for line in txt.splitlines():
            if line.startswith("# "):
                title = strip_md(line[2:])
                break
        bundle[rel] = {
            "path": rel,
            "title": title,
            "markdown": txt,
        }
    return bundle


def render_guides_js(bundle: dict[str, dict[str, str]]) -> str:
    payload = json.dumps(bundle, ensure_ascii=False, indent=2)
    return (
        "// AUTO-GENERATED by scripts/sync_docs_catalog.py — DO NOT EDIT MANUALLY.\n"
        "// 供 docs/index.html 在 file:// 协议下无跨域直接渲染 Markdown 指南与内嵌 SVG 图解。\n"
        f"window.REPO_GUIDES = {payload};\n"
    )


def render_js(catalog: dict[str, Any]) -> str:
    payload = json.dumps(catalog, ensure_ascii=False, indent=2)
    return (
        "// AUTO-GENERATED by scripts/sync_docs_catalog.py — DO NOT EDIT MANUALLY.\n"
        "// Run `python scripts/sync_docs_catalog.py` after adding days, tests, or modules.\n"
        f"window.REPO_CATALOG = {payload};\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate docs/data/catalog.js and guides_bundle.js from repository truth.")
    parser.add_argument("--check", action="store_true", help="Verify generated catalog and guides bundle are up to date.")
    args = parser.parse_args()

    catalog = build_catalog()
    js_content = render_js(catalog)
    guides_bundle = build_guides_bundle()
    guides_js = render_guides_js(guides_bundle)

    if args.check:
        if not OUT_JS.exists():
            print("[FAIL] docs/data/catalog.js does not exist.", file=sys.stderr)
            return 1
        if not OUT_GUIDES_JS.exists():
            print("[FAIL] docs/data/guides_bundle.js does not exist.", file=sys.stderr)
            return 1
        existing = OUT_JS.read_text(encoding="utf-8")
        # Ignore generatedDate line when comparing in check mode
        norm = lambda s: re.sub(r'"generatedDate":\s*"[^"]+"', '"generatedDate": ""', s)
        if norm(existing) != norm(js_content):
            print("[FAIL] docs/data/catalog.js is out of date. Run: python scripts/sync_docs_catalog.py", file=sys.stderr)
            return 1
        if OUT_GUIDES_JS.read_text(encoding="utf-8") != guides_js:
            print("[FAIL] docs/data/guides_bundle.js is out of date. Run: python scripts/sync_docs_catalog.py", file=sys.stderr)
            return 1
        print("[OK] docs/data/catalog.js and docs/data/guides_bundle.js are in sync.")
        return 0

    OUT_JS.parent.mkdir(parents=True, exist_ok=True)
    OUT_JS.write_text(js_content, encoding="utf-8")
    OUT_GUIDES_JS.write_text(guides_js, encoding="utf-8")
    st = catalog["stats"]
    print(
        f"[OK] Generated {OUT_JS.relative_to(ROOT)} & {OUT_GUIDES_JS.relative_to(ROOT)} — "
        f"{st['totalDays']} days ({st['cudaDays']} CUDA / {st['pythonDays']} Python), "
        f"{st['slidesCount']} slides ({st['slidesPages']} pages), {st['diagramsCount']} diagrams, "
        f"{st['testCases']} tests, {st['qingtianModules']} QingTian modules, "
        f"{st['speedDemonFiles']} Speed-Demon files, {st['pitfallCount']} pitfalls, "
        f"{len(catalog['checklists'])} stage checklists."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
