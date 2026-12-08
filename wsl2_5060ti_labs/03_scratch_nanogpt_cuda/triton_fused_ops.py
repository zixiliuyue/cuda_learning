#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向二：Triton Fused RMSNorm 算子（含自动回退到 PyTorch 实现与基准对比）

在 WSL2 (Ubuntu 24.04) + RTX 5060 Ti 下，Triton 可以直接把 RMSNorm 的
平方求和、倒数开方、逐元素缩放融合为单个 GPU Kernel，减少中间张量对显存带宽的往返读写。
当运行环境未安装 Triton 或处于 CPU 模式时，自动无缝回退到纯 PyTorch 实现，保证训练不中断。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

LABS_ROOT = Path(__file__).resolve().parents[1]
if str(LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(LABS_ROOT))

import common_utils  # noqa: E402

try:
    import torch
    import torch.nn as nn
except ImportError:  # 允许无 torch 环境做静态导入与语法检查
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE and torch is not None:

    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        Rstd_ptr,
        stride_x,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """单行融合 RMSNorm 前向 Kernel：一次读取完成平方均值、rstd 与缩放输出。"""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(Rstd_ptr + row, rstd)

        y = x * rstd * w
        tl.store(Y_ptr + row * stride_x + cols, y, mask=mask)

    @triton.jit
    def _rms_norm_bwd_dx_kernel(
        X_ptr,
        W_ptr,
        DY_ptr,
        Rstd_ptr,
        DX_ptr,
        stride_x,
        N,
        BLOCK_SIZE: tl.constexpr,
    ):
        """单行融合 RMSNorm 反向 dX Kernel：计算 dx = rstd * (dy*w - x * rstd^2 * mean(dy*w*x))。"""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(Rstd_ptr + row).to(tl.float32)

        m = dy * w
        x_hat = x * rstd
        dot_mean = tl.sum(m * x_hat, axis=0) / N
        dx = rstd * (m - x_hat * dot_mean)
        tl.store(DX_ptr + row * stride_x + cols, dx, mask=mask)

    class _TritonRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: "torch.Tensor", weight: "torch.Tensor", eps: float):
            orig_shape = x.shape
            N = orig_shape[-1]
            x_2d = x.contiguous().view(-1, N)
            M = x_2d.shape[0]
            block_size = triton.next_power_of_2(N)
            if block_size > 65536:
                raise ValueError(f"RMSNorm 隐藏维度 {N} 超出单块上限 65536")

            y_2d = torch.empty_like(x_2d)
            rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
            _rms_norm_fwd_kernel[(M,)](
                x_2d,
                weight,
                y_2d,
                rstd,
                x_2d.stride(0),
                N,
                eps,
                BLOCK_SIZE=block_size,
            )
            ctx.save_for_backward(x_2d, weight, rstd)
            ctx.orig_shape = orig_shape
            ctx.block_size = block_size
            return y_2d.view(orig_shape)

        @staticmethod
        def backward(ctx, dy: "torch.Tensor"):
            x_2d, weight, rstd = ctx.saved_tensors
            N = x_2d.shape[-1]
            M = x_2d.shape[0]
            dy_2d = dy.contiguous().view(M, N)
            dx_2d = torch.empty_like(x_2d)

            _rms_norm_bwd_dx_kernel[(M,)](
                x_2d,
                weight,
                dy_2d,
                rstd,
                dx_2d,
                x_2d.stride(0),
                N,
                BLOCK_SIZE=ctx.block_size,
            )
            # dw 直接用归约计算，避免多层原子加造成的竞争与精度抖动
            x_hat = x_2d.float() * rstd.unsqueeze(1)
            dw = (dy_2d.float() * x_hat).sum(dim=0).to(weight.dtype)
            return dx_2d.view(ctx.orig_shape), dw, None


def is_triton_rmsnorm_ready(device: "torch.device | str") -> bool:
    """判断当前设备是否适合启用 Triton Fused RMSNorm。"""
    if not TRITON_AVAILABLE or torch is None:
        return False
    dev_str = str(device)
    return dev_str.startswith("cuda") and torch.cuda.is_available()


def build_rmsnorm(dim: int, eps: float = 1e-6, use_triton: bool = False):
    """构造 RMSNorm 模块（支持显式开启 Triton 融合算子或纯 PyTorch 回退）。"""
    if nn is None:
        raise ImportError("需要 PyTorch 才能构造 RMSNorm 模块")

    class FusedRMSNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))
            self.prefer_triton = use_triton

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            if self.prefer_triton and is_triton_rmsnorm_ready(x.device):
                return _TritonRMSNormFn.apply(x, self.weight, self.eps).to(x.dtype)
            # 回退路径：在 fp32 下计算均方根，防止 bf16/fp16 平方累加溢出
            x_fp32 = x.float()
            normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return normed.to(x.dtype) * self.weight

    return FusedRMSNorm()


def benchmark_triton_vs_pytorch(batch: int = 8, seq_len: int = 1024, dim: int = 1024, iters: int = 100) -> int:
    """在真实 CUDA GPU 上对比 PyTorch RMSNorm 与 Triton Fused RMSNorm 精度与耗时。"""
    if torch is None or not torch.cuda.is_available():
        print("[跳过] 未检测到可用 CUDA GPU，Triton 基准测试需要在 WSL2 / Linux NVIDIA GPU 下运行。")
        return 0
    if not TRITON_AVAILABLE:
        print("[跳过] 当前环境未安装 Triton（pip install triton>=3.2.0），仅 PyTorch 回退路径可用。")
        return 0

    dev = common_utils.configure_blackwell_torch()
    dtype = dev["amp_dtype"]
    x = torch.randn((batch, seq_len, dim), device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    ref_norm = build_rmsnorm(dim, use_triton=False).to(device="cuda", dtype=dtype)
    tri_norm = build_rmsnorm(dim, use_triton=True).to(device="cuda", dtype=dtype)
    tri_norm.weight.data.copy_(ref_norm.weight.data)

    # 正确性校验（前向 + 反向梯度）
    y_ref = ref_norm(x_ref)
    y_tri = tri_norm(x)
    y_ref.sum().backward()
    y_tri.sum().backward()

    fwd_diff = (y_ref - y_tri).abs().max().item()
    bwd_diff = (x_ref.grad - x.grad).abs().max().item()
    print(f"[精度对比] GPU={dev['gpu_name']} ({dtype}) | 前向最大误差={fwd_diff:.6f} | 反向 dX 最大误差={bwd_diff:.6f}")

    def bench(fn, name: str) -> float:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        print(f"  {name:<20s}: {ms:.4f} ms / iter")
        return ms

    t_ref = bench(lambda: ref_norm(x_ref), "PyTorch RMSNorm")
    t_tri = bench(lambda: tri_norm(x), "Triton Fused")
    if t_tri > 0:
        print(f"[加速比] Triton vs PyTorch = {t_ref / t_tri:.2f}x")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Triton Fused RMSNorm 精度验证与性能基准")
    parser.add_argument("--dim", type=int, default=1024, help="隐藏层维度")
    parser.add_argument("--seq-len", type=int, default=1024, help="序列长度")
    parser.add_argument("--iters", type=int, default=100, help="基准迭代次数")
    args = parser.parse_args()
    return benchmark_triton_vs_pytorch(dim=args.dim, seq_len=args.seq_len, iters=args.iters)


if __name__ == "__main__":
    raise SystemExit(main())
