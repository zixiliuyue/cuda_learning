#!/bin/bash
set -e
echo "[Day 92] 正在编译 CUDA Graph 示例 ..."

if ! command -v nvcc &> /dev/null; then
    echo "[错误] 未找到 nvcc，请确认已安装 CUDA Toolkit 并配置 PATH。"
    exit 1
fi

mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release -j$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
echo "[Day 92] 编译成功！运行: ./build/cuda_graph"
cd ..
