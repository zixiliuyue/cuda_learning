#!/bin/bash
# 遇错立即退出，防止 CMake 或 nvcc 失败后仍打印成功提示
set -e
echo "[Day 91] 正在编译 Tensor Core (WMMA) 与 cp.async 示例 ..."

if ! command -v nvcc &> /dev/null; then
    echo "[错误] 未找到 nvcc，请确认已安装 CUDA Toolkit 并配置 PATH。"
    exit 1
fi

# 使用独立 build/ 目录隔离编译产物，不污染源码目录
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release -j$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
echo "[Day 91] 编译成功！运行: ./build/tensor_core_wmma"
cd ..
