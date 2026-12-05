@echo off
setlocal
chcp 65001 >nul
REM ============================================================================
REM 用途：构建 Day 35：Nsight 深度性能分析。
REM 执行目录：任意；所有输入与输出路径均以脚本所在目录为基准。
REM 前置依赖：CUDA Toolkit 13+ (sm_120)、nvcc 和 MSVC 2022。
REM 输入参数：无；源码、目标架构和编译选项由本脚本指定。
REM 执行流程：检查 nvcc、准备 build 目录，再直接编译 src\main.cu。
REM 输出产物：build\nsight_profiling.exe。
REM 执行说明：-lineinfo 为 Nsight Compute 提供源码行映射。
REM 本脚本不自动运行程序、不删除已有构建文件。
REM ============================================================================
set "PROJECT_DIR=%~dp0"
set "BUILD_DIR=%PROJECT_DIR%build"

where nvcc >nul 2>nul
if errorlevel 1 goto :missing_nvcc
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
if errorlevel 1 goto :mkdir_failed

REM 使用基于脚本目录的绝对路径编译源码和公共头文件。
nvcc -arch=sm_120 -O3 -std=c++14 -lineinfo ^
    -Xcompiler "/utf-8" -Xcudafe=--unicode_source_kind=UTF-8 -Xcicc=--unicode_source_kind=UTF-8 ^
    -I "%PROJECT_DIR%..\common\include" -I "%PROJECT_DIR%common\include" ^
    "%PROJECT_DIR%src\main.cu" -o "%BUILD_DIR%\nsight_profiling.exe"
if errorlevel 1 goto :compile_failed
echo [Day 35] 编译成功。
echo 产物："%BUILD_DIR%\nsight_profiling.exe"
endlocal & exit /b 0

:missing_nvcc
echo [错误] 未找到 nvcc，请安装 CUDA Toolkit 并检查 PATH。
endlocal & exit /b 1

:mkdir_failed
echo [错误] 无法创建 build 目录。
endlocal & exit /b 1

:compile_failed
echo [错误] nvcc 编译失败，请查看上方诊断。
endlocal & exit /b 1
