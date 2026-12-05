@echo off
setlocal
chcp 65001 >nul
REM ============================================================================
REM 用途：构建 Day 38：Cython + CUDA 混合编程。
REM 执行目录：任意；所有输入与输出路径均以脚本所在目录为基准。
REM 前置依赖：CUDA Toolkit (nvcc)、CMake 3.21+、Visual Studio 2022、Python 与项目 Python 构建依赖。
REM 输入参数：无；Python 构建依赖需提前安装，本脚本不自动安装依赖。
REM 执行流程：先构建 CUDA 验证程序，再调用 Python setup.py 构建 Cython 扩展。
REM 输出产物：build\Release\cython_cuda_demo.exe 和 python\ 下的 Cython 扩展。
REM 执行说明：先用 CMake 编译 CUDA 验证程序，再从 python\ 目录执行 setup.py build_ext --inplace。
REM 本脚本不自动运行程序、不删除已有构建文件。
REM ============================================================================
set "PROJECT_DIR=%~dp0"
set "BUILD_DIR=%PROJECT_DIR%build"

where nvcc >nul 2>nul
if errorlevel 1 goto :missing_nvcc
where cmake >nul 2>nul
if errorlevel 1 goto :missing_cmake
where python >nul 2>nul
if errorlevel 1 goto :missing_python

REM 步骤 1：使用 CMake 构建独立 CUDA 验证程序。
cmake -S "%PROJECT_DIR%." -B "%BUILD_DIR%" -G "Visual Studio 17 2022" -A x64
if errorlevel 1 goto :configure_failed
cmake --build "%BUILD_DIR%" --config Release
if errorlevel 1 goto :cuda_build_failed
echo [步骤 1/2] CUDA 验证程序已完成。
echo 产物："%BUILD_DIR%\Release\cython_cuda_demo.exe"

REM 步骤 2：进入 python 子目录执行 setup.py；脚本不会静默安装依赖。
pushd "%PROJECT_DIR%python"
if errorlevel 1 goto :python_dir_failed
python setup.py build_ext --inplace
if errorlevel 1 goto :cython_build_failed
popd
echo [步骤 2/2] Cython 扩展构建完成。
endlocal & exit /b 0

:missing_nvcc
echo [错误] 未找到 nvcc，请安装 CUDA Toolkit 并检查 PATH。
endlocal & exit /b 1

:missing_cmake
echo [错误] 未找到 CMake 3.21+，请安装并检查 PATH。
endlocal & exit /b 1

:missing_python
echo [错误] 未找到 Python，不能构建 Cython 扩展。
endlocal & exit /b 1

:configure_failed
echo [错误] CMake 配置失败。
endlocal & exit /b 1

:cuda_build_failed
echo [错误] CUDA 验证程序编译失败。
endlocal & exit /b 1

:python_dir_failed
echo [错误] 无法进入 python 子目录。
endlocal & exit /b 1

:cython_build_failed
popd
echo [错误] Cython 扩展编译失败。
endlocal & exit /b 1
