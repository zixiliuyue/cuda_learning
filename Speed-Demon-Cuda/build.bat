@echo off
chcp 65001 >nul
setlocal
REM ============================================================================
REM 用途：用 CMake 配置并编译本项目的 Visual Studio x64 Release 版本。
REM 参数：无；路径以本脚本所在目录为准，因此可从任意工作目录调用。
REM 依赖：CMake、Visual Studio 2022 C++ 工具链和 CUDA Toolkit 均已安装。
REM 输出：build 目录保存 CMake 缓存、编译中间文件和最终 Release 程序。
REM 覆盖影响：再次运行会复用并更新 build 目录中的构建结果。
REM ============================================================================

set "SCRIPT_DIR=%~dp0"
set "BUILD_DIR=%SCRIPT_DIR%build"

REM 先验证必要工具，避免在缺少依赖时创建不完整构建目录。
where cmake >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 CMake，请先安装 CMake 并将其加入 PATH。
    exit /b 1
)
where nvcc >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 nvcc，请先安装 CUDA Toolkit 并将其加入 PATH。
    exit /b 1
)

pushd "%SCRIPT_DIR%"
if errorlevel 1 (
    echo [错误] 无法进入项目目录：%SCRIPT_DIR%
    exit /b 1
)

echo ========================================
echo   Speed-Demon-Cuda 构建脚本（Windows）
echo ========================================
echo.
echo [1/2] 配置 CMake 项目...
cmake -S "%SCRIPT_DIR%" -B "%BUILD_DIR%" -G "Visual Studio 17 2022" -A x64
if errorlevel 1 (
    echo [错误] CMake 配置失败，请检查 Visual Studio C++ 工具链和 CUDA 配置。
    popd
    exit /b 1
)

echo.
echo [2/2] 编译 Release 版本...
cmake --build "%BUILD_DIR%" --config Release
if errorlevel 1 (
    echo [错误] 编译失败；请查看上方 CMake 输出。
    popd
    exit /b 1
)

popd
echo.
echo [完成] 构建成功，CMake 构建目录：%BUILD_DIR%
endlocal
exit /b 0
