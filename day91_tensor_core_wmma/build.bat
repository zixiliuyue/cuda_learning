@echo off
setlocal
chcp 65001 >nul

REM ============================================================================
REM 用途：使用 CMake 配置并编译 第 91 天：Tensor Core WMMA 与 cp.async 双缓冲 GEMM 示例。
REM 执行目录：脚本自动切换到自身目录，CMake 构建文件写入本目录的 build 子目录。
REM 前置条件：CUDA Toolkit/nvcc、CMake 3.21 或更高版本、Visual Studio 2022 x64。
REM 参数与输出：不接收参数；Release 可执行文件位于 build\Release\tensor_core_wmma.exe。
REM 错误处理：缺少工具、配置失败或编译失败时返回非零退出码，并保留 build 目录供检查。
REM ============================================================================

REM 固定工作目录，避免从 src 或其他目录调用时把 build 创建到错误位置。
pushd "%~dp0"
if errorlevel 1 (
    echo [错误] 无法进入脚本目录。
    endlocal
    exit /b 1
)

REM 预先检查工具是否可调用，错误时统一由失败标签恢复目录并退出。
where nvcc >nul 2>nul
if errorlevel 1 goto :missing_nvcc
where cmake >nul 2>nul
if errorlevel 1 goto :missing_cmake

REM 配置 Visual Studio 2022 x64 工程；build 目录仅存放 CMake 中间文件和产物。
if not exist build mkdir build
if errorlevel 1 goto :create_build_failed
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
if errorlevel 1 goto :configure_failed

REM 编译 Release 配置；出错时不继续打印成功信息。
cmake --build build --config Release
if errorlevel 1 goto :build_failed

echo [成功] 第 91 天 编译完成：build\Release\tensor_core_wmma.exe
popd
endlocal & exit /b 0

:missing_nvcc
echo [错误] 未找到 nvcc，请安装 CUDA Toolkit 并配置 PATH。
goto :failure

:missing_cmake
echo [错误] 未找到 CMake，请安装 CMake 3.21 或更高版本并配置 PATH。
goto :failure

:create_build_failed
echo [错误] 无法创建 build 目录。
goto :failure

:configure_failed
echo [错误] CMake 配置失败，请检查 CUDA、Visual Studio 和生成器配置。
goto :failure

:build_failed
echo [错误] Release 编译失败，请查看上方 CMake/MSVC 错误日志。
goto :failure

:failure
popd
endlocal & exit /b 1
