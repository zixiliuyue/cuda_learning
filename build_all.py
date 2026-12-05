# -*- coding: utf-8 -*-
"""
============================================================================
build_all.py  —  CUDA 40+天项目 一键编译验证脚本（无需 CMake）
============================================================================

功能：
    自动定位 MSVC(Windows) 主机编译器环境，调用 nvcc 直接编译各天
    的 main.cu，并汇总每个项目的编译成功/失败情况。
    默认按可用 CPU 和主机内存限制并发数，最多同时编译 4 个目标。
    这是本项目的"验收工具"——验收标准为：所有可独立编译的项目编译通过。

用法：
    python build_all.py                 # 自动根据 nvcc 版本选择默认架构
    python build_all.py sm_89           # 手动指定目标架构（如 RTX 40 系 Ada）
    python build_all.py --jobs 2        # 自动选择架构，并发上限设为 2

环境要求：
    - 已安装 CUDA Toolkit（nvcc 在 PATH 中）；本项目在 CUDA 12.x / 13.x 上验证通过
    - Windows：安装 Visual Studio 2022（含 MSVC），脚本会自动定位 cl.exe
    - Linux/macOS：需有 gcc/clang，脚本直接调用 nvcc

CUDA 13 重要变化（本项目已全部适配）：
    - nvcc 不再支持 sm_50 ~ sm_70，最低 sm_75
    - cudaDeviceProp 的 memoryClockRate / memoryBusWidth /
      singleToDoublePrecisionPerfRatio 字段被移除，改用 cudaDeviceGetAttribute
============================================================================
"""
import argparse
import os
import re
import sys
import glob
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
COMMON_INC = os.path.join(ROOT, "common", "include")
OUT_DIR = os.path.join(os.environ.get("TEMP", os.path.join(ROOT, "_tmp")), "cuda40_build")

# 对齐 CMakeLists.txt 的 CUDA 版本 -> 默认架构映射（按最低版本从高到低匹配）
# 因为单文件 nvcc 编译只传一个 -arch，需确保所选架构在对应 CUDA 主版本中受支持
CUDA_ARCH_BY_MIN_VERSION = (
    ((13, 0), "sm_120"),  # CUDA 13+：支持 Blackwell (RTX 50 系列)
    ((12, 0), "sm_89"),   # CUDA 12.x：支持到 Hopper，默认选更通用的 Ada (RTX 40 系列)
    ((11, 0), "sm_80"),   # CUDA 11.x：CUDA 11.0 起支持 Ampere，避免早期 11.x 不认识 sm_86/sm_89
)
FALLBACK_ARCH = "sm_75"  # 更早 CUDA 版本或无法解析版本时回退到 Turing

# 编译失败日志过滤关键词：涵盖 nvcc fatal、普通编译错误及常见链接器错误
FAILURE_KEYWORDS = ("error", "fatal", "cannot find", "undefined reference")

# 自动并发采用保守资源预算：最多 4 个任务，并为系统预留 2 GiB，
# 每个 nvcc 任务按 2 GiB 主机内存估算，避免大工程同时编译挤占系统资源。
MAX_AUTO_JOBS = 4
MEMORY_RESERVE_BYTES = 2 * 1024 ** 3
MEMORY_PER_JOB_BYTES = 2 * 1024 ** 3
OUTPUT_LOCK = threading.Lock()

# 需额外链接库/选项的特殊项目
EXTRA_ARGS = {
    "day12_dynamic_parallel": ["-rdc=true", "-lcudadevrt"],  # 动态并行：可重定位设备代码
    "day13_cublas": ["-lcublas"],                            # cuBLAS 库
    "day14_cufft": ["-lcufft"],                              # cuFFT 库
    "day32_cusparse": ["-lcusparse"],                        # cuSPARSE 稀疏矩阵库
}

# 不需要独立编译的 day（依赖外部库或没有 main() 入口）
SKIP_DAYS = {
    "day36_pybind11_cuda",      # 需要 pybind11 头文件，只能通过 CMake 编译
    "day37_ctypes_cuda",        # 共享库（无 main()），只能通过 CMake 编译
    "day40_pytorch_cuda_extension",  # 需要 PyTorch 头文件，只能通过 setup.py 编译
}

# 需要特殊编译选项的 day
SPECIAL_OPTIONS = {
    "day31_flash_attention": ["-O1"],  # LLVM 后端在 -O3 下内存不足，降为 -O1
}

# 额外需要编译的路径（非 day*/src/main.cu 格式）
EXTRA_SOURCES = [
    {
        "name": "common_cuda_kernels_demo",
        "src": os.path.join(ROOT, "common", "cuda_kernels", "demo.cu"),
        "inc": os.path.join(ROOT, "common", "cuda_kernels"),
    },
]


def find_msvc_bin():
    """在 Windows 上定位 MSVC 的 cl.exe 所在目录，返回 None 表示未找到。"""
    patterns = [
        r"C:\Program Files\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64",
        r"C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64",
    ]
    for p in patterns:
        hits = glob.glob(os.path.join(p, "cl.exe"))
        if hits:
            return os.path.dirname(sorted(hits)[-1])  # 取版本最高的
    return None


def parse_nvcc_version(version_output):
    """从 nvcc --version 输出文本中解析 (major, minor) 版本元组，无法识别时返回 None。"""
    if not version_output:
        return None
    # 优先匹配标准的 "release X.Y"，其次兜底匹配 "VX.Y"；返回整数元组避免字符串版本比较错误
    match = re.search(r"release\s+(\d+)\.(\d+)", version_output)
    if not match:
        match = re.search(r"\bV(\d+)\.(\d+)", version_output)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)))


def select_default_arch(version):
    """根据 CUDA (major, minor) 版本选择兼容的默认 -arch 架构。"""
    if version is None:
        return FALLBACK_ARCH
    for min_version, arch in CUDA_ARCH_BY_MIN_VERSION:
        if version >= min_version:
            return arch
    return FALLBACK_ARCH


def detect_nvcc_version(env=None):
    """调用 nvcc --version 探测工具链是否存在并解析版本元组。"""
    try:
        r = subprocess.run(
            ["nvcc", "--version"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise RuntimeError("未找到 nvcc，请确认已安装 CUDA Toolkit 并将其加入 PATH") from exc

    if r.returncode != 0:
        detail = (r.stderr or r.stdout or "").strip()
        raise RuntimeError("执行 nvcc --version 失败(退出码 %d): %s" % (r.returncode, detail))

    combined = "\n".join(part for part in (r.stdout, r.stderr) if part)
    return parse_nvcc_version(combined)


def extract_failure_lines(stderr, stdout, returncode=1):
    """提取编译失败的关键日志行，覆盖 nvcc fatal、普通 error 与 stdout 中的报错。"""
    all_lines = [line.strip() for line in ((stderr or "") + "\n" + (stdout or "")).splitlines() if line.strip()]
    if not all_lines:
        return ["nvcc 退出码为 %d，且未产生任何输出" % returncode]

    # 先按关键错误词过滤（含 nvcc fatal），避免只匹配 error 导致漏掉 fatal 信息
    matched = [
        line for line in all_lines
        if any(kw in line.lower() for kw in FAILURE_KEYWORDS)
    ]
    if matched:
        return matched

    # 兜底返回末尾若干行，防止编译器输出非预期格式时静默失败
    return all_lines[-5:]


def detect_available_memory_bytes():
    """读取可用物理内存。

    返回：可用内存字节数；平台接口不可用时返回 None。
    """
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                """Windows GlobalMemoryStatusEx 所需的内存状态结构。"""
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            get_memory_status = ctypes.windll.kernel32.GlobalMemoryStatusEx
            get_memory_status.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
            get_memory_status.restype = ctypes.c_int
            if get_memory_status(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except (AttributeError, OSError, ValueError):
            return None
        return None

    # Linux/macOS 使用 sysconf 获取空闲物理页数及页大小。
    try:
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        if available_pages > 0 and page_size > 0:
            return available_pages * page_size
    except (AttributeError, OSError, ValueError):
        pass
    return None


def select_worker_count(cpu_count=None, available_memory_bytes=None, jobs_cap=None):
    """按资源预算计算并发数。

    参数：cpu_count 为可用逻辑 CPU 数，available_memory_bytes 为可用内存字节数，
    jobs_cap 为用户设置的并发上限。
    返回：不超过自动资源预算和 jobs_cap 的正整数任务数。
    """
    if cpu_count is None:
        cpu_count = os.cpu_count() or 1
    cpu_count = max(1, int(cpu_count))

    if available_memory_bytes is None:
        available_memory_bytes = detect_available_memory_bytes()

    # CPU 保留约一半给系统和交互任务；内存未知时退回单任务，优先保证稳定。
    cpu_jobs = max(1, cpu_count // 2)
    if available_memory_bytes is None:
        memory_jobs = 1
    else:
        usable_memory = max(0, int(available_memory_bytes) - MEMORY_RESERVE_BYTES)
        memory_jobs = max(1, usable_memory // MEMORY_PER_JOB_BYTES)

    workers = max(1, min(MAX_AUTO_JOBS, cpu_jobs, memory_jobs))
    if jobs_cap is not None:
        workers = min(workers, max(1, int(jobs_cap)))
    return workers


def parse_arguments(argv=None):
    """解析可选 GPU 架构和并发上限。

    参数：argv 为待解析参数列表；省略时使用命令行参数。
    返回：包含 arch 与 jobs 的 argparse.Namespace。
    """
    parser = argparse.ArgumentParser(description="并行编译仓库中的独立 CUDA 示例")
    parser.add_argument("arch", nargs="?", help="nvcc 目标架构，例如 sm_89")
    parser.add_argument(
        "-j", "--jobs", type=int, default=None,
        help="并发上限；实际任务数仍受自动 CPU/内存预算约束",
    )
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs 必须是大于等于 1 的整数")
    return args


def build_nvcc_command(arch, src, out, extra_inc=None, extra_flags=None):
    """构造统一的 nvcc 命令，并在 Windows 上显式设置各编译前端的 UTF-8 编码。"""
    cmd = ["nvcc", "-arch=" + arch, "-I", COMMON_INC]
    if extra_inc:
        cmd += ["-I", extra_inc]
    cmd += [src, "-o", out]
    # Windows 上分别设置 MSVC、cudafe 和 cicc 的输入字符集，避免 UTF-8 中文被误解析。
    if os.name == "nt":
        cmd += [
            "-Xcompiler", "/utf-8",
            "-Xcudafe=--unicode_source_kind=UTF-8",
            "-Xcicc=--unicode_source_kind=UTF-8",
        ]
    if extra_flags:
        cmd += extra_flags
    return cmd


def compile_target(name, cmd, out, env):
    """执行单个目标的 nvcc 编译并统一打印结果与失败原因，返回是否成功。"""
    r = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r.returncode == 0 and os.path.exists(out):
        with OUTPUT_LOCK:
            print("  [OK]   %s" % name)
        return True

    with OUTPUT_LOCK:
        print("  [FAIL] %s" % name)
        for line in extract_failure_lines(r.stderr, r.stdout, r.returncode):
            print("         " + line)
    return False


def main(argv=None):
    args = parse_arguments(argv)
    env = os.environ.copy()

    # Windows 下把 MSVC 加入 PATH，供 nvcc 调用主机编译器
    if os.name == "nt":
        msvc = find_msvc_bin()
        if msvc:
            env["PATH"] = msvc + os.pathsep + env["PATH"]
            print("[环境] MSVC:", msvc)
        else:
            print("[警告] 未找到 MSVC，请确认已安装 Visual Studio 2022")

    # 编译前先探测 nvcc 可用性与版本，避免缺失工具链或架构不兼容导致整批失败
    try:
        cuda_version = detect_nvcc_version(env)
    except RuntimeError as exc:
        print("[错误]", exc)
        sys.exit(1)

    if args.arch:
        arch = args.arch
        arch_source = "手动指定"
    else:
        arch = select_default_arch(cuda_version)
        arch_source = "按 nvcc 版本自动选择"
        if cuda_version is None:
            print("[警告] 无法解析 nvcc 版本号，将使用回退架构:", arch)

    if cuda_version is not None:
        print("[环境] CUDA 版本: %d.%d" % cuda_version)
    print("[环境] 目标架构: %s (%s)" % (arch, arch_source))
    print("=" * 60)

    # 确认工具链存在并确定架构后，再按需创建输出目录，避免 import 或提前失败时留空目录
    os.makedirs(OUT_DIR, exist_ok=True)

    days = sorted(glob.glob(os.path.join(ROOT, "day*")))
    ok, fail, skip = [], [], []
    targets = []
    exe_ext = ".exe" if os.name == "nt" else ""

    for day in days:
        name = os.path.basename(day)
        src = os.path.join(day, "src", "main.cu")
        if not os.path.exists(src):
            continue
        if name in SKIP_DAYS:
            print("  [SKIP] %s (需要 CMake 编译)" % name)
            skip.append(name)
            continue

        out = os.path.join(OUT_DIR, name + exe_ext)
        extra_flags = []
        # Day 39: NCCL 在 Windows 上不可用，定义 HAS_NCCL=0
        if name == "day39_nccl_allreduce":
            extra_flags.append("-DHAS_NCCL=0")
        extra_flags += EXTRA_ARGS.get(name, [])
        # 特殊编译选项（如降低优化等级避免 LLVM OOM）
        extra_flags += SPECIAL_OPTIONS.get(name, [])

        cmd = build_nvcc_command(arch, src, out, extra_flags=extra_flags)
        targets.append((name, cmd, out))

    # 编译额外源文件（如 common/cuda_kernels/demo.cu）
    for extra in EXTRA_SOURCES:
        if not os.path.exists(extra["src"]):
            continue
        out = os.path.join(OUT_DIR, extra["name"] + exe_ext)
        cmd = build_nvcc_command(arch, extra["src"], out, extra_inc=extra["inc"])
        targets.append((extra["name"], cmd, out))

    cpu_count = os.cpu_count() or 1
    available_memory = detect_available_memory_bytes()
    workers = select_worker_count(
        cpu_count=cpu_count,
        available_memory_bytes=available_memory,
        jobs_cap=args.jobs,
    )
    memory_text = (
        "%.1f GiB" % (available_memory / (1024 ** 3))
        if available_memory is not None else "未知"
    )
    print("[并行] 最大并发: %d (逻辑 CPU: %d, 可用内存: %s)" % (workers, cpu_count, memory_text))

    # nvcc 调用彼此独立；线程池只负责并发等待子进程，不共享 CUDA 编译状态。
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(targets)))) as executor:
        futures = {
            executor.submit(compile_target, name, cmd, out, env): name
            for name, cmd, out in targets
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                succeeded = future.result()
            except Exception as exc:
                with OUTPUT_LOCK:
                    print("  [FAIL] %s" % name)
                    print("         编译任务异常: %s" % exc)
                succeeded = False
            (ok if succeeded else fail).append(name)

    ok.sort()
    fail.sort()

    print("=" * 60)
    print("编译成功: %d / %d (跳过: %d)" % (len(ok), len(ok) + len(fail), len(skip)))
    if fail:
        print("失败项目:", ", ".join(fail))
        sys.exit(1)
    print("全部编译通过！")


if __name__ == "__main__":
    main()
