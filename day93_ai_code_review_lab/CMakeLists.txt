cmake_minimum_required(VERSION 3.18)

project(day93_ai_code_review_lab VERSION 1.0.0 DESCRIPTION "Day 93: AI 代码审阅与排错靶场" LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../common/include)
    set(COMMON_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../common/include)
else()
    set(COMMON_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/common/include)
endif()
include_directories(${COMMON_INCLUDE})

if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90 100 120)
elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0")
    set(CMAKE_CUDA_ARCHITECTURES 50 61 70 75 80 86 89 90)
else()
    set(CMAKE_CUDA_ARCHITECTURES 50 52 61 70 75)
endif()

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    # nvcc 的 CUDA 前端也需显式按 UTF-8 解析源码中的中文字符串。
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--unicode_source_kind=UTF-8>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcicc=--unicode_source_kind=UTF-8>)
endif()

add_executable(ai_code_review_lab src/main.cu)

if(WIN32)
    set_target_properties(ai_code_review_lab PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/$<CONFIG>)
endif()
