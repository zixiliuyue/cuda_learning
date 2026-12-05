@echo off
chcp 65001 >nul
REM ============================================================================
REM 用途：检查本机 localhost:8080 服务后，依次执行三阶段压测。
REM 参数：无；交互时输入 v1_bad 或 v2_good 作为报告文件名前缀。
REM 依赖：目标服务须提供 /stats；curl、hey、PowerShell、timeout 可用。
REM 输出：脚本目录 results 子目录内的三份时间戳报告。
REM 资源影响：最多发送 7500 个请求、最高并发 100；脚本不会启动或停止服务。
REM ============================================================================

setlocal enabledelayedexpansion

REM ============================================================
REM 一键运行所有压测对比脚本 (Windows 版本)
REM 使用方法: run_all_loadtests.bat
REM ============================================================

set "SCRIPT_DIR=%~dp0"
set "BASE_URL=http://localhost:8080"
set "OUTPUT_DIR=%SCRIPT_DIR%results"
REM 先确认工具和服务，避免无效输入或依赖缺失后留下空报告目录。
where curl >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 curl。
    exit /b 1
)
where hey >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 hey。安装命令：go install github.com/rakyll/hey@latest
    exit /b 1
)
set "SERVICE_UP=0"
for /l %%i in (1,1,30) do (
    curl --fail --silent --show-error --max-time 2 "%BASE_URL%/stats" >nul 2>nul
    if not errorlevel 1 (
        set "SERVICE_UP=1"
        goto :service_found
    )
    timeout /t 1 /nobreak >nul
)
:service_found
if "%SERVICE_UP%"=="0" (
    echo [错误] 未检测到服务，请先在 localhost:8080 启动 v1_bad 或 v2_good。
    exit /b 1
)

REM 以 PowerShell 的固定格式生成文件名，兼容不同 Windows 日期区域设置。
for /f "delims=" %%T in ('powershell.exe -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "TIMESTAMP=%%T"
if not defined TIMESTAMP (
    echo [错误] 无法生成结果文件时间戳。
    exit /b 1
)
if not exist "%OUTPUT_DIR%\" mkdir "%OUTPUT_DIR%"
if errorlevel 1 (
    echo [错误] 无法创建结果目录：%OUTPUT_DIR%
    exit /b 1
)

pushd "%SCRIPT_DIR%"
if errorlevel 1 (
    echo [错误] 无法进入脚本目录：%SCRIPT_DIR%
    exit /b 1
)

cls
echo.
echo ╔═════════════════════════════════════════╗
echo ║      Speed Demon 压测对比工具           ║
echo ╚═════════════════════════════════════════╝
echo.

REM 检查服务是否启动
echo [信息] 服务已就绪。

echo.
echo ==========================================
echo 收集当前服务信息
echo ==========================================
curl -s "%BASE_URL%/stats"
echo.

echo.
echo ==========================================
echo 开始压测
echo ==========================================
echo [INFO] 压测目标: %BASE_URL%
echo [INFO] 结果目录: %OUTPUT_DIR%
echo [INFO] 时间戳: %TIMESTAMP%
echo.

set "VERSION="
set /p "VERSION=请输入当前服务版本 (v1_bad/v2_good)："

if /i not "%VERSION%"=="v1_bad" if /i not "%VERSION%"=="v2_good" (
    echo [错误] 版本必须是 v1_bad 或 v2_good。
    popd
    exit /b 1
)

echo [信息] 即将对 %VERSION% 进行压测，时间戳：%TIMESTAMP%

echo.
echo ==========================================
echo 步骤 1: 预热
echo ==========================================
echo [信息] 预热：500 次请求，并发 10。
hey -n 500 -c 10 -disable-keepalive=false "%BASE_URL%/api/product?id=123" > "%OUTPUT_DIR%\%VERSION%_warmup_%TIMESTAMP%.txt" 2>&1
if errorlevel 1 set "FAILED_STAGE=预热"
if defined FAILED_STAGE goto :loadtest_failed
echo [完成] 预热完成。

timeout /t 5 /nobreak >nul

echo.
echo ==========================================
echo 步骤 2: 基准测试
echo ==========================================
echo [信息] 基准测试：2000 次请求，并发 50。
hey -n 2000 -c 50 -disable-keepalive=false "%BASE_URL%/api/product?id=123" > "%OUTPUT_DIR%\%VERSION%_baseline_%TIMESTAMP%.txt" 2>&1
if errorlevel 1 set "FAILED_STAGE=基准测试"
if defined FAILED_STAGE goto :loadtest_failed
echo [完成] 基准测试完成。

timeout /t 10 /nobreak >nul

echo.
echo ==========================================
echo 步骤 3: 高并发测试
echo ==========================================
echo [信息] 高并发测试：5000 次请求，并发 100。
hey -n 5000 -c 100 -disable-keepalive=false "%BASE_URL%/api/product?id=123" > "%OUTPUT_DIR%\%VERSION%_high_%TIMESTAMP%.txt" 2>&1
if errorlevel 1 set "FAILED_STAGE=高并发测试"
if defined FAILED_STAGE goto :loadtest_failed
echo [完成] 高并发测试完成。

echo.
echo ==========================================
echo 压测完成!
echo ==========================================

set "HIGH_FILE=%OUTPUT_DIR%\%VERSION%_high_%TIMESTAMP%.txt"
echo [信息] 高并发报告：%HIGH_FILE%

echo.
echo 关键指标:
if exist "%HIGH_FILE%" (
    findstr /c:"Requests/sec" /c:"P99" /c:"P95" /c:"P90" /c:"P50" "%HIGH_FILE%"
)

echo.
echo [提示] 切换到另一个版本的服务后，可再次运行本脚本并比较报告。
echo.
echo 下一步操作:
echo   1. Ctrl+C 停止当前服务
echo   2. 启动另一个版本的服务
echo   3. 再次运行此脚本
echo   4. 对比两个版本的性能差异
echo.

popd
endlocal
exit /b 0

:loadtest_failed
echo [错误] %FAILED_STAGE%失败；报告保存在：%OUTPUT_DIR%
popd
endlocal
exit /b 1
