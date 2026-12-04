#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Day 93: AI 代码审阅与排错清单 — Python 静态审查提示演示。"""


CHECKLIST = [
    ("1. __syncthreads() 分支死锁", "检查栅栏是否处于 if(tid < n) 内部，非整除 Block 会卡死"),
    ("2. 跨线程写竞态 (Data Race)", "多个线程向同地址 += 时需改用 Block 归约 + atomicAdd"),
    ("3. float4 对齐与尾部越界", "切片指针未必 16B 对齐，元素数未必是 4 的倍数"),
    ("4. 假并行循环", "检查是否忘记按 blockIdx*blockDim+threadIdx 划分数据"),
    ("5. 漏检异步错误", "Kernel 后紧跟 cudaGetLastError()，调试期配合 compute-sanitizer"),
]


def main():
    print("=" * 64)
    print("Day 93: AI 生成 CUDA 代码审阅清单")
    print("=" * 64)
    for title, desc in CHECKLIST:
        print(f"  {title}\n    -> {desc}")
    print("\n对应靶场源码: day93_ai_code_review_lab/src/main.cu")


if __name__ == "__main__":
    main()
