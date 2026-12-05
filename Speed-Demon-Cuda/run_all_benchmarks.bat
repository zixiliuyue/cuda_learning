@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion
REM ============================================================================
REM 用途：运行 08_benchmarks 下已编译的 CUDA 基准程序并保存完整输出。
REM 参数：无；Release 目录存在时优先使用，否则查找 08_benchmarks 根目录。
REM 依赖：先从本目录运行 build.bat；需要已生成的 .exe 程序。
REM 输出：脚本目录 benchmark_results 下生成带日期时间的文本报告。
REM 资源影响：程序会占用 CPU/GPU；每个基准顺序运行，失败时仍会继续其他程序。
REM ============================================================================

set "SCRIPT_DIR=%~dp0"
set "BUILD_DIR=%SCRIPT_DIR%build"
set "BENCH_DIR=%SCRIPT_DIR%08_benchmarks"
set "RESULTS_DIR=%SCRIPT_DIR%benchmark_results"
set "FAILURES=0"
set "PROGRAM_COUNT=0"

REM 固定工作目录，保证从其他目录调用时也能找到构建产物。
pushd "%SCRIPT_DIR%"
if errorlevel 1 (
    echo [错误] 无法进入项目目录：%SCRIPT_DIR%
    exit /b 1
)

if not exist "%BUILD_DIR%\" (
    echo [错误] 未找到 build 构建目录，请先运行 build.bat。
    popd
    exit /b 1
)
if not exist "%BENCH_DIR%\" (
    echo [错误] 未找到基准目录：%BENCH_DIR%
    popd
    exit /b 1
)

if not exist "%RESULTS_DIR%\" mkdir "%RESULTS_DIR%"
if errorlevel 1 (
    echo [错误] 无法创建结果目录：%RESULTS_DIR%
    popd
    exit /b 1
)

REM 使用 PowerShell 生成与 Windows 区域日期格式无关的文件名时间戳。
for /f "delims=" %%T in ('powershell.exe -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "TIMESTAMP=%%T"
if not defined TIMESTAMP (
    echo [错误] 无法生成结果文件时间戳。
    popd
    exit /b 1
)
set "RESULT_FILE=%RESULTS_DIR%
esult_%TIMESTAMP%.txt"
>"%RESULT_FILE%" echo Speed-Demon-Cuda 基准结果：%DATE% %TIME%

REM 优先执行 Release 配置的程序；不存在时兼容旧版直接输出到基准目录的项目。
if exist "%BENCH_DIR%\Release\" (
    set "EXE_DIR=%BENCH_DIR%\Release"
) else (
    set "EXE_DIR=%BENCH_DIR%"
)

echo [信息] 基准程序目录：!EXE_DIR!
echo [信息] 结果文件：%RESULT_FILE%
echo.
for %%F in ("!EXE_DIR!\*.exe") do (
    if exist "%%~fF" (
        set /a PROGRAM_COUNT+=1
        echo 正在运行：%%~nxF
        >>"%RESULT_FILE%" echo.
        >>"%RESULT_FILE%" echo ===== %%~nxF =====
        "%%~fF" >>"%RESULT_FILE%" 2>&1
        if !errorlevel! neq 0 (
            echo [失败] %%~nxF 返回错误码 !errorlevel!。
            >>"%RESULT_FILE%" echo [失败] 退出码：!errorlevel!
            set /a FAILURES+=1
        ) else (
            echo [通过] %%~nxF
            >>"%RESULT_FILE%" echo [通过]
        )
    )
)

if !PROGRAM_COUNT! equ 0 (
    echo [错误] 在 !EXE_DIR! 中没有找到可执行文件，请先构建基准程序。
    >>"%RESULT_FILE%" echo 没有找到可执行文件。
    popd
    exit /b 1
)

echo.
echo [完成] 已运行 !PROGRAM_COUNT! 个程序，失败 !FAILURES! 个。
echo [信息] 完整结果已保存到：%RESULT_FILE%
popd
if !FAILURES! neq 0 exit /b 1
exit /b 0
