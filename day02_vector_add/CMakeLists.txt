# 最低要求 3.18，因为该版本起才原生支持 CMAKE_CUDA_ARCHITECTURES 等现代 CUDA 属性
cmake_minimum_required(VERSION 3.18)

# 同时启用 CXX(C++) 与 CUDA 语言，使 CMake 能分别调度主机编译器与 nvcc
project(day02_vector_add VERSION 1.0.0 DESCRIPTION "Day 2: 向量加法 — CUDA执行模型" LANGUAGES CXX CUDA)

# 统一锁定 C++14 且禁止隐式降级，避免不同平台/编译器默认标准不一致导致编译差异
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 优先复用仓库公共头文件 ../common/include（如 cuda_utils.h、timer.h）；
# 若本目录被单独拷贝运行，则回退到本地 common/include，保证两种结构都能找到头文件
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../common/include)
    set(COMMON_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../common/include)
else()
    set(COMMON_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/common/include)
endif()
# 将选中的目录注入编译器头文件搜索路径（等价于 -I）
include_directories(${COMMON_INCLUDE})

# ============================================================
# CUDA 架构选择（版本感知，确保跨 CUDA 版本都能编译）
#   - CUDA 13+：移除了 sm_50~sm_70，仅支持 sm_75 及以上（含 Blackwell sm_120）
#   - CUDA 12.x：支持 sm_50 到 sm_90
#   - 更早版本：使用传统架构列表
# ============================================================
# 按 nvcc 版本动态设定目标 GPU 算力代号（Compute Capability）列表，防止新版本编译已废弃架构时报错
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90 100 120)
elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0")
    set(CMAKE_CUDA_ARCHITECTURES 50 61 70 75 80 86 89 90)
else()
    set(CMAKE_CUDA_ARCHITECTURES 50 52 61 70 75)
endif()

# Windows/MSVC：源码为 UTF-8（含中文注释），用 /utf-8 消除 C4819 代码页警告
if(MSVC)
    # 仅针对 C++ 编译阶段生效，直接向 MSVC 传递 /utf-8
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
    # nvcc 自身不识别 /utf-8，需通过 -Xcompiler= 透传给底层 MSVC 主机编译器
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
endif()

# 声明可执行目标 vector_add（Linux 下默认输出为 build/vector_add）
add_executable(vector_add src/main.cu)

# Windows 多配置生成器默认输出目录可能随 IDE 变化，显式固定到 build/<Config>/ 以对齐文档运行命令
if(WIN32)
    set_target_properties(vector_add PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/$<CONFIG>)
endif()
