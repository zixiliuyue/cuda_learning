@echo off
setlocal
chcp 65001 >nul

REM ============================================================================
REM 用途：构建 第 40 天 的 CUDA Kernel 验证程序，并安装 PyTorch CUDA 扩展。
REM 执行目录：脚本自动切换到自身所在目录；构建文件写入本目录的 build 子目录。
REM 前置条件：CUDA Toolkit/nvcc、CMake、Visual Studio 2022、Python 3 和 PyTorch。
REM 参数与输出：不接收参数；Release 验证程序位于 build\Release，扩展安装到当前 Python 环境。
REM 注意：python setup.py install 会修改当前 Python 环境，建议先激活虚拟环境。
REM ============================================================================

REM 固定工作目录，保证从任意路径启动时 CMake 和 Python 源文件路径都正确。
pushd "%~dp0"
if errorlevel 1 (
    echo [错误] 无法进入脚本目录。
    endlocal
    exit /b 1
)

REM 检查 CUDA 编译器和 CMake，避免后续命令出现难以理解的“不是命令”错误。
where nvcc >nul 2>nul
if errorlevel 1 goto :missing_nvcc
where cmake >nul 2>nul
if errorlevel 1 goto :missing_cmake

REM 第一阶段：配置并编译 Kernel 验证程序。
echo [阶段 1/2] 使用 CMake 编译 Kernel 验证程序……
if not exist build mkdir build
if errorlevel 1 goto :create_build_failed
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
if errorlevel 1 goto :configure_failed
cmake --build build --config Release
if errorlevel 1 goto :build_failed
echo [阶段 1/2] 完成；验证程序：build\Release\verify_kernels.exe

REM 第二阶段：安装 Python 扩展。此步骤需要当前 Python 环境已安装 torch。
echo [阶段 2/2] 安装 PyTorch 扩展……
where python >nul 2>nul
if errorlevel 1 goto :missing_python
python setup.py install
if errorlevel 1 goto :python_install_failed

echo [阶段 2/2] 完成；演示命令：python python\demo.py
echo [成功] 两个构建阶段均已完成。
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
echo [错误] CMake 配置失败，请检查 CUDA、Visual Studio 和 CMake 生成器。
goto :failure

:build_failed
echo [错误] Kernel 验证程序编译失败。
goto :failure

:missing_python
echo [错误] 未找到 Python，无法安装 PyTorch 扩展。
goto :failure

:python_install_failed
echo [错误] PyTorch 扩展安装失败，请确认当前 Python 环境已安装 torch。
goto :failure

:failure
popd
endlocal & exit /b 1
