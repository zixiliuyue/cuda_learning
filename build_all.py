# -*- coding: utf-8 -*-
"""
============================================================================
build_all.py  —  CUDA 40+天项目 一键编译验证脚本（无需 CMake）
============================================================================

功能：
    自动定位 MSVC(Windows) 主机编译器环境，调用 nvcc 直接编译各天
    的 main.cu，并汇总每个项目的编译成功/失败情况。
    这是本项目的"验收工具"——验收标准为：所有可独立编译的项目编译通过。

用法：
    python build_all.py                 # 自动根据 nvcc 版本选择默认架构
    python build_all.py sm_89           # 手动指定目标架构（如 RTX 40 系 Ada）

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
import os
import re
import sys
import glob
import subprocess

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


def build_nvcc_command(arch, src, out, extra_inc=None, extra_flags=None):
    """构造统一的 nvcc 编译命令，集中处理公共头文件与 Windows 编码选项。"""
    cmd = ["nvcc", "-arch=" + arch, "-I", COMMON_INC]
    if extra_inc:
        cmd += ["-I", extra_inc]
    cmd += [src, "-o", out]
    # Windows/MSVC：用 /utf-8 消除中文源码的 C4819 警告
    if os.name == "nt":
        cmd += ["-Xcompiler", "/utf-8"]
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
        print("  [OK]   %s" % name)
        return True

    print("  [FAIL] %s" % name)
    for line in extract_failure_lines(r.stderr, r.stdout, r.returncode):
        print("         " + line)
    return False


def main():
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

    if len(sys.argv) > 1:
        arch = sys.argv[1]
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
        if compile_target(name, cmd, out, env):
            ok.append(name)
        else:
            fail.append(name)

    # 编译额外源文件（如 common/cuda_kernels/demo.cu）
    for extra in EXTRA_SOURCES:
        if not os.path.exists(extra["src"]):
            continue
        out = os.path.join(OUT_DIR, extra["name"] + exe_ext)
        cmd = build_nvcc_command(arch, extra["src"], out, extra_inc=extra["inc"])
        if compile_target(extra["name"], cmd, out, env):
            ok.append(extra["name"])
        else:
            fail.append(extra["name"])

    print("=" * 60)
    print("编译成功: %d / %d (跳过: %d)" % (len(ok), len(ok) + len(fail), len(skip)))
    if fail:
        print("失败项目:", ", ".join(fail))
        sys.exit(1)
    print("全部编译通过！")


if __name__ == "__main__":
    main()