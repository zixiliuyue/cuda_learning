#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_all.py 单元测试
=====================

验证版本识别、默认架构选择以及编译失败日志提取（含 nvcc fatal）逻辑。
仅使用标准库 unittest，兼容 python3 -m unittest 与 pytest。
"""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

# 将仓库根目录加入搜索路径，保证从任意工作目录运行测试都能导入 build_all
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import build_all  # noqa: E402


class TestBuildAll(unittest.TestCase):
    """覆盖 build_all 的版本探测、架构映射与失败输出逻辑。"""

    def test_parse_nvcc_version(self):
        """标准 release 字段、仅 V 前缀以及无效文本都能正确解析。"""
        sample_v12 = (
            "nvcc: NVIDIA (R) Cuda compiler driver\n"
            "Cuda compilation tools, release 12.0, V12.0.140\n"
        )
        sample_v13 = "Cuda compilation tools, release 13.1, V13.1.115\n"
        sample_v_only = "V11.8.89"

        self.assertEqual(build_all.parse_nvcc_version(sample_v12), (12, 0))
        self.assertEqual(build_all.parse_nvcc_version(sample_v13), (13, 1))
        self.assertEqual(build_all.parse_nvcc_version(sample_v_only), (11, 8))
        self.assertIsNone(build_all.parse_nvcc_version(""))
        self.assertIsNone(build_all.parse_nvcc_version("unknown compiler output"))

    def test_select_default_arch(self):
        """不同 CUDA 主版本应映射到各自支持的默认架构。"""
        self.assertEqual(build_all.select_default_arch((13, 1)), "sm_120")
        self.assertEqual(build_all.select_default_arch((13, 0)), "sm_120")
        self.assertEqual(build_all.select_default_arch((12, 8)), "sm_89")
        self.assertEqual(build_all.select_default_arch((12, 0)), "sm_89")
        self.assertEqual(build_all.select_default_arch((11, 8)), "sm_80")
        self.assertEqual(build_all.select_default_arch((10, 2)), "sm_75")
        self.assertEqual(build_all.select_default_arch(None), "sm_75")

    def test_select_worker_count_respects_resource_limits(self):
        """自动任务数受 CPU、内存预算和用户设置的并发上限共同约束。"""
        gib = 1024 ** 3
        self.assertEqual(build_all.select_worker_count(16, 16 * gib), 4)
        self.assertEqual(build_all.select_worker_count(2, 32 * gib), 1)
        self.assertEqual(build_all.select_worker_count(16, 5 * gib), 1)
        with mock.patch("build_all.detect_available_memory_bytes", return_value=None):
            self.assertEqual(build_all.select_worker_count(16), 1)
        self.assertEqual(build_all.select_worker_count(16, 16 * gib, jobs_cap=2), 2)
        self.assertEqual(build_all.select_worker_count(16, 16 * gib, jobs_cap=8), 4)

    def test_detect_available_memory_uses_posix_sysconf(self):
        """Linux/macOS 路径按可用物理页数和页大小计算内存。"""
        values = {"SC_AVPHYS_PAGES": 100, "SC_PAGE_SIZE": 4096}
        with mock.patch("build_all.os.name", "posix"):
            with mock.patch("build_all.os.sysconf", create=True, side_effect=lambda key: values[key]):
                self.assertEqual(build_all.detect_available_memory_bytes(), 409600)

    def test_parse_arguments_keeps_arch_and_accepts_jobs_cap(self):
        """原有架构位置参数兼容，并能读取并发上限。"""
        args = build_all.parse_arguments(["sm_89", "--jobs", "2"])
        self.assertEqual(args.arch, "sm_89")
        self.assertEqual(args.jobs, 2)

    def test_build_nvcc_command_enables_utf8_frontends_on_windows(self):
        """Windows 编译命令同时将 MSVC 与 CUDA 前端输入编码设为 UTF-8。"""
        with mock.patch("build_all.os.name", "nt"):
            command = build_all.build_nvcc_command("sm_120", "main.cu", "main.exe")
        self.assertIn("/utf-8", command)
        self.assertIn("-Xcudafe=--unicode_source_kind=UTF-8", command)
        self.assertIn("-Xcicc=--unicode_source_kind=UTF-8", command)

    def test_extract_failure_lines_captures_fatal_and_stdout(self):
        """失败提取应捕获 nvcc fatal、stdout 错误以及无关键词时的兜底输出。"""
        # 场景 1：nvcc 仅报 fatal（不含 error），必须能被保留
        fatal_stderr = "nvcc fatal   : Value 'sm_120' is not defined for option 'gpu-architecture'\n"
        self.assertEqual(
            build_all.extract_failure_lines(fatal_stderr, "", returncode=1),
            ["nvcc fatal   : Value 'sm_120' is not defined for option 'gpu-architecture'"],
        )

        # 场景 2：Windows MSVC 部分报错打在 stdout 上时也应被捕获
        msvc_stdout = "main.cu(10): error: identifier \"foo\" is undefined\n"
        self.assertEqual(
            build_all.extract_failure_lines("", msvc_stdout, returncode=2),
            ['main.cu(10): error: identifier "foo" is undefined'],
        )

        # 场景 3：无明显 error/fatal 关键词时，兜底返回非空日志末尾行
        misc_stderr = "line 1\nline 2\nsomething unexpected happened\n"
        self.assertEqual(
            build_all.extract_failure_lines(misc_stderr, "", returncode=1),
            ["line 1", "line 2", "something unexpected happened"],
        )

        # 场景 4：完全空输出时给出退出码提示
        self.assertEqual(
            build_all.extract_failure_lines("", "", returncode=127),
            ["nvcc 退出码为 127，且未产生任何输出"],
        )

    def test_detect_nvcc_version_missing_binary(self):
        """找不到 nvcc 时应抛出清晰异常而非继续批量失败。"""
        with mock.patch("subprocess.run", side_effect=FileNotFoundError("nvcc not found")):
            with self.assertRaises(RuntimeError) as ctx:
                build_all.detect_nvcc_version()
            self.assertIn("未找到 nvcc", str(ctx.exception))

    def test_compile_target_prints_fatal_on_failure(self):
        """compile_target 失败时应打印 [FAIL] 与 fatal 原因，成功时打印 [OK]。"""
        fake_fail = mock.Mock(
            returncode=1,
            stdout="",
            stderr="nvcc fatal   : Unsupported gpu architecture 'compute_120'\n",
        )
        buf = io.StringIO()
        with mock.patch("subprocess.run", return_value=fake_fail):
            with redirect_stdout(buf):
                ok = build_all.compile_target("day01_hello_cuda", ["nvcc"], "/nonexistent/out", {})
        self.assertFalse(ok)
        output = buf.getvalue()
        self.assertIn("[FAIL] day01_hello_cuda", output)
        self.assertIn("nvcc fatal", output)

        # 校验产物存在且 returncode == 0 时判定成功
        with tempfile.NamedTemporaryFile() as tmp:
            fake_ok = mock.Mock(returncode=0, stdout="", stderr="")
            buf_ok = io.StringIO()
            with mock.patch("subprocess.run", return_value=fake_ok):
                with redirect_stdout(buf_ok):
                    ok = build_all.compile_target("day01_hello_cuda", ["nvcc"], tmp.name, {})
            self.assertTrue(ok)
            self.assertIn("[OK]   day01_hello_cuda", buf_ok.getvalue())


if __name__ == "__main__":
    unittest.main()
