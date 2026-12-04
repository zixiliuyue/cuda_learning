#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Day 91: Tensor Core (WMMA) 与 cp.async 双缓冲 — Python 概念对照与真机校验。"""


def explain_tensor_core_pipeline():
    """打印标量 GEMM -> WMMA -> cp.async 双缓冲的演进对照。"""
    print("=" * 64)
    print("Day 91: Tensor Core (WMMA) 与 cp.async 异步双缓冲")
    print("=" * 64)
    print(
        "1. 标量 CUDA Core Tiled: 每线程 FMA，吞吐受限于单指令计算粒度。\n"
        "2. WMMA Tensor Core:     32 线程协同计算 16x16x16 矩阵块 (FP16->FP32)。\n"
        "3. cp.async 双缓冲:      GMEM->SMEM 不经过寄存器中转，算 buf[curr] 时\n"
        "                         异步预取 buf[next]，将访存延迟隐藏在计算之后。\n"
        "对应 C++ 源码:           day91_tensor_core_wmma/src/main.cu"
    )


def main():
    explain_tensor_core_pipeline()
    try:
        import torch
    except ImportError:
        print("[提示] 当前环境未安装 PyTorch，已输出核心原理对照。")
        return

    if not torch.cuda.is_available():
        print("[提示] 当前环境无可用 CUDA GPU，请在带显卡环境中运行 ./build/tensor_core_wmma。")
        return

    # 真机环境下对照 PyTorch 半精度矩阵乘（底层走 cuBLAS Tensor Core）
    a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    b = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    c = torch.matmul(a, b)
    print(f"[PyTorch CUDA] FP16 matmul 输出形状: {tuple(c.shape)}, dtype={c.dtype}")


if __name__ == "__main__":
    main()
