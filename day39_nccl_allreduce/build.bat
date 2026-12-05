@echo off
setlocal
chcp 65001 >nul
REM ============================================================================
REM 用途：构建 Day 39：NCCL AllReduce 示例。
REM 执行目录：任意；所有输入与输出路径均以脚本所在目录为基准。
REM 前置依赖：CUDA Toolkit、CMake 3.21+ 和 Visual Studio 2022 x64。
REM 输入参数：无；具体构建模式由 CMake 根据平台和 NCCL 可用性选择。
REM 执行流程：检查工具、配置 CMake，再编译 NCCL 或 CPU 模拟目标。
REM 输出产物：build\Release\nccl_demo.exe。
REM 执行说明：未找到 NCCL 时按 CMake 配置构建 CPU 模拟版；真实多 GPU NCCL 通信需 Linux。
REM 本脚本不自动运行程序、不删除已有构建文件。
REM ============================================================================
set "PROJECT_DIR=%~dp0"
set "BUILD_DIR=%PROJECT_DIR%build"

REM 先检查工具依赖，再调用 CMake 生成器。
where nvcc >nul 2>nul
if errorlevel 1 goto :missing_nvcc
where cmake >nul 2>nul
if errorlevel 1 goto :missing_cmake

REM 项目 CMakeLists.txt 会按已安装的 CUDA 版本选择目标架构。
cmake -S "%PROJECT_DIR%." -B "%BUILD_DIR%" -G "Visual Studio 17 2022" -A x64
if errorlevel 1 goto :configure_failed

REM 编译 Release 配置；不清理已有产物，也不自动启动程序。
cmake --build "%BUILD_DIR%" --config Release
if errorlevel 1 goto :build_failed

echo [Day 39] 编译成功。
echo 产物："%BUILD_DIR%\Release\nccl_demo.exe"
endlocal & exit /b 0

:missing_nvcc
echo [错误] 未找到 nvcc，请安装 CUDA Toolkit 并检查 PATH。
endlocal & exit /b 1

:missing_cmake
echo [错误] 未找到 CMake 3.21+，请安装并检查 PATH。
endlocal & exit /b 1

:configure_failed
echo [错误] CMake 配置失败，请查看上方诊断。
endlocal & exit /b 1

:build_failed
echo [错误] 编译失败，请查看上方编译器输出。
endlocal & exit /b 1
