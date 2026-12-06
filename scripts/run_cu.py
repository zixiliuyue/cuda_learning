# -*- coding: utf-8 -*-
"""
单文件 CUDA (.cu) 编译与运行脚本，供 VS Code Code Runner、tasks.json 与 launch.json 使用。

用法:
    python scripts/run_cu.py <path/to/file.cu> [arch]
    python scripts/run_cu.py <path/to/file.cu> --build-only --debug --out build/_debug/current
"""
import argparse
import ctypes
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import build_all  # noqa: E402


def configure_console_utf8():
    """在 Windows 控制台临时切换为 UTF-8 代码页，返回恢复回调。"""
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    if os.name != "nt":
        return lambda: None

    try:
        kernel32 = ctypes.windll.kernel32
        prev_out_cp = kernel32.GetConsoleOutputCP()
        kernel32.SetConsoleOutputCP(65001)
        return lambda: kernel32.SetConsoleOutputCP(prev_out_cp) if prev_out_cp else None
    except (AttributeError, OSError):
        return lambda: None


def parse_args(argv=None):
    """解析源文件、架构及编译调试开关。"""
    parser = argparse.ArgumentParser(description="编译并运行单个 CUDA (.cu) 源文件")
    parser.add_argument("src", help="目标 .cu 文件路径")
    parser.add_argument("arch_pos", nargs="?", help="可选目标架构（如 sm_120），兼容位置参数")
    parser.add_argument("--arch", dest="arch_opt", help="目标架构（如 sm_120、sm_89）")
    parser.add_argument("--out", help="指定输出可执行文件路径（Windows 上若无 .exe 会自动补全）")
    parser.add_argument("--build-only", action="store_true", help="仅编译不执行（供 tasks/launch 使用）")
    parser.add_argument("--debug", action="store_true", help="生成主机与设备调试符号（供断点调试使用）")
    return parser.parse_args(argv)


def resolve_project_context(src_path):
    """根据源文件路径解析所属 day 目录名与附加编译参数。"""
    try:
        rel_path = os.path.relpath(src_path, ROOT)
    except ValueError:
        return None, None, []

    if rel_path.startswith(".."):
        return None, None, []

    parts = rel_path.split(os.sep)
    top_dir = parts[0] if parts else ""
    day_name = top_dir if top_dir.startswith("day") else None

    extra_flags = []
    if day_name:
        if day_name == "day39_nccl_allreduce":
            extra_flags.append("-DHAS_NCCL=0")
        extra_flags += build_all.EXTRA_ARGS.get(day_name, [])
        extra_flags += build_all.SPECIAL_OPTIONS.get(day_name, [])

    return rel_path, day_name, extra_flags


def make_output_path(src_path, rel_path, custom_out=None):
    """生成可执行文件路径；未显式指定时输出到临时目录避免污染源码目录。"""
    exe_ext = ".exe" if os.name == "nt" else ""
    if custom_out:
        out_path = os.path.abspath(custom_out)
        if exe_ext and not out_path.lower().endswith(exe_ext):
            out_path += exe_ext
        return out_path

    stem = os.path.splitext(rel_path or os.path.basename(src_path))[0]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "cuda_app"
    return os.path.join(build_all.OUT_DIR, safe_name + exe_ext)


def main(argv=None):
    restore_cp = configure_console_utf8()
    try:
        args = parse_args(argv)
        src_path = os.path.abspath(args.src)
        if not os.path.isfile(src_path):
            print("[错误] 找不到源文件:", src_path, file=sys.stderr, flush=True)
            return 1

        rel_path, day_name, extra_flags = resolve_project_context(src_path)
        if day_name in build_all.SKIP_DAYS:
            print(
                "[提示] %s 属于扩展/共享库项目，需通过 CMake 或 setup.py 构建，不支持单文件直接运行。"
                % day_name,
                file=sys.stderr,
                flush=True,
            )
            return 1

        if args.debug:
            extra_flags += ["-g", "-G"]
            if os.name == "nt":
                extra_flags += ["-Xcompiler", "/Zi"]

        env = os.environ.copy()
        if os.name == "nt":
            msvc = build_all.find_msvc_bin()
            if msvc:
                env["PATH"] = msvc + os.pathsep + env.get("PATH", "")

        try:
            cuda_version = build_all.detect_nvcc_version(env)
        except RuntimeError as exc:
            print("[错误]", exc, file=sys.stderr, flush=True)
            return 1

        arch = (
            args.arch_opt
            or args.arch_pos
            or os.environ.get("CUDA_ARCH")
            or build_all.select_default_arch(cuda_version)
        )

        out_path = make_output_path(src_path, rel_path, args.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        cmd = build_all.build_nvcc_command(
            arch=arch,
            src=src_path,
            out=out_path,
            extra_inc=os.path.dirname(src_path),
            extra_flags=extra_flags,
        )

        label = rel_path or os.path.basename(src_path)
        mode_tag = " [debug]" if args.debug else ""
        print("[编译] %s (arch=%s)%s" % (label, arch, mode_tag), flush=True)
        compile_res = subprocess.run(cmd, env=env)
        if compile_res.returncode != 0 or not os.path.exists(out_path):
            print("[失败] nvcc 编译未通过 (exit=%d)" % compile_res.returncode, file=sys.stderr, flush=True)
            return compile_res.returncode or 1

        if args.build_only:
            print("[完成] %s" % out_path, flush=True)
            return 0

        print("[运行] %s" % out_path, flush=True)
        print("-" * 60, flush=True)
        run_res = subprocess.run([out_path], cwd=os.path.dirname(src_path), env=env)
        return run_res.returncode
    finally:
        restore_cp()


if __name__ == "__main__":
    sys.exit(main())
