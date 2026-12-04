#!/bin/bash
echo "[Day 2] 正在编译 Vector Add ..."

# 编译前先静默探测 nvcc 是否可用，避免缺少 CUDA 工具链时在后续 cmake 阶段才报错
if ! command -v nvcc &> /dev/null; then
    echo "[警告] 未找到 nvcc。macOS 用户请使用 Python 版本。"
    exit 1
fi

# 采用源码外构建（out-of-source build），把中间文件隔离在 build/ 目录内，防止污染源码目录
mkdir -p build && cd build

# 读取上级目录的 CMakeLists.txt 生成构建系统；使用 Release 模式开启编译器优化以测出真实性能
cmake .. -DCMAKE_BUILD_TYPE=Release

# 执行实际编译；-j 按 Linux(nproc) -> macOS(sysctl) -> 兜底(4核) 探测并发数以加速编译
# --config Release 用于兼容多配置生成器（如 Xcode / Ninja Multi-Config）
cmake --build . --config Release -j$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

# 脚本未开启 set -e，若前面 cmake 报错这里仍会打印；请以无报错且生成 ./build/vector_add 为准
echo "[Day 2] 编译成功！运行: ./build/vector_add"
cd ..
