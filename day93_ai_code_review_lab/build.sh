#!/bin/bash
set -e
echo "[Day 93] 正在编译 AI 代码审阅与排错靶场 ..."

if ! command -v nvcc &> /dev/null; then
    echo "[错误] 未找到 nvcc，请确认已安装 CUDA Toolkit 并配置 PATH。"
    exit 1
fi

mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release -j$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
echo "[Day 93] 编译成功！运行: ./build/ai_code_review_lab"
cd ..
