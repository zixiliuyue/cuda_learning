# 最低要求 3.18，确保原生支持 CMAKE_CUDA_ARCHITECTURES
cmake_minimum_required(VERSION 3.18)

project(day91_tensor_core_wmma VERSION 1.0.0 DESCRIPTION "Day 91: Tensor Core (WMMA) 与 cp.async 异步双缓冲" LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 优先复用仓库公共头文件 ../common/include；独立拷贝本目录时回退到本地 common/include
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../common/include)
    set(COMMON_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../common/include)
else()
    set(COMMON_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/common/include)
endif()
include_directories(${COMMON_INCLUDE})

# 注意：nvcuda::wmma 需要 Volta/Turing (sm_70+) 才可用，因此跳过 sm_50/sm_61 避免编不过
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90 100 120)
else()
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
endif()

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    # nvcc 的 CUDA 前端也需显式按 UTF-8 解析源码中的中文字符串。
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--unicode_source_kind=UTF-8>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcicc=--unicode_source_kind=UTF-8>)
endif()

add_executable(tensor_core_wmma src/main.cu)

if(WIN32)
    set_target_properties(tensor_core_wmma PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/$<CONFIG>)
endif()
