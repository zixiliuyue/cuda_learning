@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion
REM ============================================================================
REM 用途：用 hey 对本机 localhost:8080 的产品接口进行单版本压测。
REM 参数：第一个参数只能是 v1_bad 或 v2_good，仅用于结果文件命名。
REM 依赖：Go 安装的 hey、curl，以及已启动并提供 /stats 的目标服务。
REM 流程：先做 500 次预热，再做 2000 次基准和 5000 次高并发请求。
REM 输出：在脚本目录 results 中保存三份完整报告，并显示高并发关键指标。
REM 资源影响：总计 7500 个请求，最高并发为 100；本脚本不会启停目标服务。
REM ============================================================================

set "SCRIPT_DIR=%~dp0"
set "TARGET=%~1"
set "BASE_URL=http://localhost:8080"
set "OUTPUT_DIR=%SCRIPT_DIR%results"

REM 限定文件名前缀，防止任意输入混入结果文件路径。
if /i not "%TARGET%"=="v1_bad" if /i not "%TARGET%"=="v2_good" (
    echo 用法：%~nx0 ^<v1_bad^|v2_good^>
    exit /b 1
)
where hey >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 hey。安装命令：go install github.com/rakyll/hey@latest
    exit /b 1
)
where curl >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 curl，无法检查本机服务状态。
    exit /b 1
)
curl --fail --silent --show-error --max-time 3 "%BASE_URL%/stats" >nul 2>nul
if errorlevel 1 (
    echo [错误] 服务未就绪：%BASE_URL%/stats
    exit /b 1
)

if not exist "%OUTPUT_DIR%\" mkdir "%OUTPUT_DIR%"
if errorlevel 1 (
    echo [错误] 无法创建结果目录：%OUTPUT_DIR%
    exit /b 1
)
REM 用固定格式生成时间戳，避免中文 Windows 的日期区域格式影响文件名。
for /f "delims=" %%T in ('powershell.exe -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "TIMESTAMP=%%T"
if not defined TIMESTAMP (
    echo [错误] 无法生成结果文件时间戳。
    exit /b 1
)

echo [信息] 压测版本：%TARGET%
echo [信息] 服务地址：%BASE_URL%
echo [信息] 结果目录：%OUTPUT_DIR%
echo [信息] 时间戳：%TIMESTAMP%

echo.
echo [1/3] 预热：500 次请求，并发 10。
hey -n 500 -c 10 "%BASE_URL%/api/product?id=123" >"%OUTPUT_DIR%\%TARGET%_warmup_%TIMESTAMP%.txt" 2>&1
if errorlevel 1 set "FAILED_STAGE=预热"
if defined FAILED_STAGE goto :test_failed

timeout /t 5 /nobreak >nul
echo [2/3] 基准：2000 次请求，并发 50。
hey -n 2000 -c 50 "%BASE_URL%/api/product?id=123" >"%OUTPUT_DIR%\%TARGET%_baseline_%TIMESTAMP%.txt" 2>&1
if errorlevel 1 set "FAILED_STAGE=基准测试"
if defined FAILED_STAGE goto :test_failed

timeout /t 10 /nobreak >nul
echo [3/3] 高并发：5000 次请求，并发 100。
hey -n 5000 -c 100 "%BASE_URL%/api/product?id=123" >"%OUTPUT_DIR%\%TARGET%_high_concurrency_%TIMESTAMP%.txt" 2>&1
if errorlevel 1 set "FAILED_STAGE=高并发测试"
if defined FAILED_STAGE goto :test_failed

set "LATEST_FILE=%OUTPUT_DIR%\%TARGET%_high_concurrency_%TIMESTAMP%.txt"
echo.
echo [完成] 报告已写入：%OUTPUT_DIR%
echo [摘要] 高并发测试关键指标：
findstr /c:"Requests/sec" /c:"Summary" /c:"Slowest" /c:"Fastest" /c:"Average" /c:"P99" /c:"P95" /c:"P90" /c:"P50" "%LATEST_FILE%"
echo.
echo 提示：分别对 v1_bad 和 v2_good 运行后，可以比较两组报告。
endlocal
exit /b 0

:test_failed
echo [错误] %FAILED_STAGE%失败；详细输出请检查 results 中本次生成的报告。
endlocal
exit /b 1
