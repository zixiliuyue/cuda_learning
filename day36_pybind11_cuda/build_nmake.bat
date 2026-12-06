@echo off
setlocal
chcp 65001 >nul

REM ============================================================================
REM 用途：为 当前项目生成 NMake Makefile，并编译 Debug 版本。
REM 执行目录：任意目录；脚本以自身所在目录作为项目根目录。
REM 前置依赖：Visual Studio 2022 C++ x64 工具、CMake、CUDA Toolkit (nvcc)。
REM 输入参数：无。
REM 生成文件：build-nmake\Makefile。
REM 生成程序或库：由本项目 CMakeLists.txt 指定。
REM 行为：使用独立的 build-nmake 目录，不覆盖现有 Visual Studio build 目录。
REM ============================================================================

REM 根据脚本所在目录定位项目，允许从资源管理器或任意终端目录运行。
set "PROJECT_DIR=%~dp0"
set "BUILD_DIR=%PROJECT_DIR%build-nmake"

REM 如果当前不是 VS 2022 x64 开发环境，则自动加载 VS 2022 的 x64 编译环境。
if /I "%VSCMD_ARG_TGT_ARCH%"=="x64" goto :check_tools

REM 按 VS 2022 常见版本查找安装目录，避免依赖额外的 vswhere 命令。
for %%E in (Community Professional Enterprise BuildTools) do if exist "%ProgramFiles%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=%ProgramFiles%\Microsoft Visual Studio\2022\%%E"
if not defined VSINSTALL for %%E in (Community Professional Enterprise BuildTools) do if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\%%E"
if not defined VSINSTALL goto :missing_vs2022

set "VCVARS64=%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS64%" goto :missing_vcvars
call "%VCVARS64%" >nul
if errorlevel 1 goto :vcvars_failed

:check_tools
REM 优先使用 CUDA_PATH 指向的 Toolkit，避免 PATH 中的 nvcc 指向另一套 CUDA。
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "PATH=%CUDA_PATH%\bin;%PATH%"

REM 在配置项目之前确认编译器、NMake、CMake 和 nvcc 均可用。
where cl >nul 2>nul
if errorlevel 1 goto :missing_cl
where nmake >nul 2>nul
if errorlevel 1 goto :missing_nmake
where cmake >nul 2>nul
if errorlevel 1 goto :missing_cmake
where nvcc >nul 2>nul
if errorlevel 1 goto :missing_nvcc
REM 使用当前终端的 Python，保证生成模块与运行演示的解释器版本一致。
where python >nul 2>nul
if errorlevel 1 goto :missing_python
for /f "delims=" %%P in ('where python') do if not defined DEMO_PYTHON set "DEMO_PYTHON=%%P"

REM 使用单配置 NMake 生成器；Debug 配置由 CMAKE_BUILD_TYPE 指定。
REM NMake 不支持 -A x64，x64 架构由上面加载的 vcvars64.bat 保证。
cmake -S "%PROJECT_DIR%." -B "%BUILD_DIR%" -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Debug -DPYTHON_EXECUTABLE="%DEMO_PYTHON%"
if errorlevel 1 goto :configure_failed

REM 通过 CMake 调用 NMake 编译本项目的全部默认目标。
cmake --build "%BUILD_DIR%"
if errorlevel 1 goto :build_failed

echo [构建] NMake Makefile 生成并编译成功。
echo Makefile 路径："%BUILD_DIR%\Makefile"
echo 构建目录："%BUILD_DIR%"
endlocal & exit /b 0

:missing_vs2022
echo [错误] 未找到带 C++ x64 工具的 Visual Studio 2022。
echo 请在 Visual Studio Installer 中安装“使用 C++ 的桌面开发”工作负载。
endlocal & exit /b 1

:missing_vcvars
echo [错误] 未找到 VS 2022 的 vcvars64.bat。
echo 请在 Visual Studio Installer 中修复或安装 MSVC x64 工具。
endlocal & exit /b 1

:vcvars_failed
echo [错误] 加载 VS 2022 x64 编译环境失败。
endlocal & exit /b 1

:missing_cl
echo [错误] 未找到 cl.exe，请安装 Visual Studio 2022 C++ x64 工具。
endlocal & exit /b 1

:missing_nmake
echo [错误] 未找到 nmake.exe，请在 VS Installer 中安装 C++ Build Tools。
endlocal & exit /b 1

:missing_cmake
echo [错误] 未找到 CMake，请安装 CMake 并将其加入 PATH。
endlocal & exit /b 1

:missing_nvcc
echo [错误] 未找到 nvcc，请检查 CUDA_PATH 或 CUDA Toolkit 的 PATH 配置。
endlocal & exit /b 1

:missing_python
echo [错误] 未找到 Python，请安装 Python 并将其加入 PATH。
endlocal & exit /b 1

:configure_failed
echo [错误] CMake 配置失败，请检查上方 CUDA、MSVC 和 NMake 诊断。
endlocal & exit /b 1

:build_failed
echo [错误] NMake 编译失败，请查看上方编译器输出。
endlocal & exit /b 1
