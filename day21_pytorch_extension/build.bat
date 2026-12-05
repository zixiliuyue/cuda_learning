@echo off
setlocal
chcp 65001 >nul
REM ============================================================================
REM 用途：构建 Day 21 的 PyTorch Extension Demo 示例。
REM 执行目录：任意；脚本以自身所在目录作为项目根目录。
REM 前置依赖：CUDA Toolkit (nvcc)、CMake 3.21+、Visual Studio 2022 C++ x64 组件。
REM 输入参数：无；读取本目录中的 CMakeLists.txt。
REM 生成产物：build\Release\pytorch_extension_demo.exe。
REM 行为：只配置和编译，不自动运行程序，不删除已有构建产物。
REM ============================================================================
REM 根据脚本所在目录定位项目路径，确保从任意当前目录调用时都能找到源码。
set "PROJECT_DIR=%~dp0"
set "BUILD_DIR=%PROJECT_DIR%build"

REM 在 CMake 写入构建目录之前检查编译器和构建工具是否可用。
where nvcc >nul 2>nul
if errorlevel 1 goto :missing_nvcc
where cmake >nul 2>nul
if errorlevel 1 goto :missing_cmake

REM 在项目本地 build 目录生成 Visual Studio 2022 x64 构建工程。
cmake -S "%PROJECT_DIR%." -B "%BUILD_DIR%" -G "Visual Studio 17 2022" -A x64
if errorlevel 1 goto :configure_failed

REM 编译所选配置，并保留 build 目录中的 CMake 产物。
cmake --build "%BUILD_DIR%" --config Release
if errorlevel 1 goto :build_failed

echo [Day 21] 编译成功。
echo 产物路径："%BUILD_DIR%\Release\pytorch_extension_demo.exe"
endlocal & exit /b 0

:missing_nvcc
echo [错误] 未找到 nvcc，请安装 CUDA Toolkit 并检查 PATH。
endlocal & exit /b 1

:missing_cmake
echo [错误] 未找到 CMake，请安装 CMake 3.21+ 并检查 PATH。
endlocal & exit /b 1

:configure_failed
echo [错误] CMake 配置失败，请检查 CUDA、Visual Studio 生成器和上方诊断。
endlocal & exit /b 1

:build_failed
echo [错误] 编译失败，请查看上方编译器输出。
endlocal & exit /b 1
