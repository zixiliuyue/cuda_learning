#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Day 92: CUDA Graph 捕获与重放 — PyTorch CUDAGraph 对照示例。"""


def explain_cuda_graph():
    """说明 CUDA Graph 如何消减高频小算子的 CPU 发射延迟。"""
    print("=" * 64)
    print("Day 92: CUDA Graph 消除小 Kernel 启动开销")
    print("=" * 64)
    print(
        "1. 痛点: Decode 阶段单 Kernel 仅几微秒，CPU 发射开销比算力还贵。\n"
        "2. 做法: 固定静态缓冲区地址 -> Stream Capture 建图 -> cudaGraphLaunch 重放。\n"
        "3. PyTorch 等价 API: g = torch.cuda.CUDAGraph(); with torch.cuda.graph(g): ...\n"
        "对应 C++ 源码:       day92_cuda_graph/src/main.cu"
    )


def main():
    explain_cuda_graph()
    try:
        import torch
    except ImportError:
        print("[提示] 当前环境未安装 PyTorch，已输出原理与 PyTorch API 对照。")
        return

    if not torch.cuda.is_available():
        print("[提示] 当前环境无可用 CUDA GPU，跳过 torch.cuda.CUDAGraph 实测。")
        return

    # 真实 GPU 环境演示 PyTorch 原生 CUDAGraph 捕获与重放
    static_x = torch.randn(4096, device="cuda")
    static_y = torch.empty_like(static_x)

    # 先预热一次以确保缓存分配完成
    _ = static_x * 0.999 + 0.001
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tmp = static_x
        for _ in range(20):
            tmp = tmp * 0.999 + 0.001
        static_y.copy_(tmp)

    new_input = torch.ones_like(static_x)
    static_x.copy_(new_input)
    g.replay()
    torch.cuda.synchronize()
    print(f"[PyTorch CUDAGraph] 重放完成，输出前 3 项: {static_y[:3].tolist()}")


if __name__ == "__main__":
    main()
