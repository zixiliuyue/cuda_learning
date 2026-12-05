@echo off
setlocal
chcp 65001 >nul
REM ============================================================================
REM 用途：构建 Day 36：pybind11 CUDA Python 扩展。
REM 执行目录：任意；所有输入与输出路径均以脚本所在目录为基准。
REM 前置依赖：CUDA Toolkit、CMake 3.21+、Visual Studio 2022 x64、Git 和网络。
REM 输入参数：无；构建配置由本项目 CMakeLists.txt 指定。
REM 执行流程：检查工具和 Git，配置 CMake 并编译 Python 扩展。
REM 输出产物：build\cuda_pybind*.pyd。
REM 执行说明：CMake FetchContent 首次会下载 pybind11；生成可被 Python import 的 .pyd 模块。
REM 本脚本不自动运行程序、不删除已有构建文件。
REM ============================================================================
set "PROJECT_DIR=%~dp0"
set "BUILD_DIR=%PROJECT_DIR%build"

REM 先检查工具依赖，再调用 CMake 生成器。
where nvcc >nul 2>nul
if errorlevel 1 goto :missing_nvcc
where cmake >nul 2>nul
if errorlevel 1 goto :missing_cmake
where git >nul 2>nul
if errorlevel 1 goto :missing_git

REM 项目 CMakeLists.txt 会按已安装的 CUDA 版本选择目标架构。
cmake -S "%PROJECT_DIR%." -B "%BUILD_DIR%" -G "Visual Studio 17 2022" -A x64
if errorlevel 1 goto :configure_failed

REM 编译 Release 配置；不清理已有产物，也不自动启动程序。
cmake --build "%BUILD_DIR%" --config Release
if errorlevel 1 goto :build_failed

echo [Day 36] 编译成功。
echo 产物："%BUILD_DIR%\cuda_pybind*.pyd"
endlocal & exit /b 0

:missing_nvcc
echo [错误] 未找到 nvcc，请安装 CUDA Toolkit 并检查 PATH。
endlocal & exit /b 1

:missing_cmake
echo [错误] 未找到 CMake 3.21+，请安装并检查 PATH。
endlocal & exit /b 1

:missing_git
echo [错误] 未找到 Git；pybind11 FetchContent 需要 Git 和网络。
endlocal & exit /b 1

:configure_failed
echo [错误] CMake 配置失败，请查看上方诊断。
endlocal & exit /b 1

:build_failed
echo [错误] 编译失败，请查看上方编译器输出。
endlocal & exit /b 1
