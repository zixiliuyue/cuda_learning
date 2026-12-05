@echo off
chcp 65001 >nul
REM ============================================================================
REM 用途：运行四个 Go 示例目录中的基准测试，并生成 Markdown 汇总。
REM 参数：无；脚本会按自身目录定位项目和 benchmark_results 输出目录。
REM 依赖：Go 工具链及各目标目录中的 Go 测试。
REM 输出：benchmark_results 下的时间戳原始输出和汇总文件。
REM 结果：任一基准失败会记录失败状态，结束时返回非零退出码。
REM ============================================================================

setlocal enabledelayedexpansion

echo ========================================
echo    Speed-Demon Benchmark Runner
echo ========================================
echo.

set "PROJECT_ROOT=%~dp0"
set "RESULTS_DIR=%PROJECT_ROOT%benchmark_results"
set "FAILED=0"
where go >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Go，请先安装 Go 并配置 PATH。
    exit /b 1
)
if not exist "%RESULTS_DIR%\" mkdir "%RESULTS_DIR%"
if errorlevel 1 (
    echo [错误] 无法创建结果目录：%RESULTS_DIR%
    exit /b 1
)
REM 固定时间戳格式，避免地区日期格式破坏文件名。
for /f "delims=" %%T in ('powershell.exe -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "TIMESTAMP=%%T"
if not defined TIMESTAMP (
    echo [错误] 无法生成结果文件时间戳。
    exit /b 1
)
set "SUMMARY_FILE=%RESULTS_DIR%\summary_!TIMESTAMP!.md"

echo 项目目录：%PROJECT_ROOT%
echo 结果目录：%RESULTS_DIR%
echo.

echo # 基准测试汇总 > "%SUMMARY_FILE%"
echo 生成时间：%date% %time% >> "%SUMMARY_FILE%"
for /f "tokens=*" %%v in ('go version') do echo Go 版本：%%v >> "%SUMMARY_FILE%"
echo. >> "%SUMMARY_FILE%"

goto :main

:run_benchmark
set "dir=%~1"
set "name=%~2"

echo ----------------------------------------
echo 正在运行基准：%name%
echo 目录：%dir%
echo ----------------------------------------

if exist "%dir%" (
    pushd "%dir%"
    
    set "output_file=%RESULTS_DIR%\%name%_!TIMESTAMP!.txt"
    
    echo ## %name% >> "%SUMMARY_FILE%"
    echo. >> "%SUMMARY_FILE%"
    
    go test -bench=. -benchmem -run=^$ -count=1 > "%output_file%" 2>&1
    if !errorlevel! equ 0 (
        type "%output_file%" | findstr /r "Benchmark PASS FAIL ok" >> "%SUMMARY_FILE%" 2>nul
        
        echo. >> "%SUMMARY_FILE%"
        echo.
        echo [通过] 基准测试完成。
    ) else (
        type "%output_file%"
        echo Status: FAILED >> "%SUMMARY_FILE%"
        echo. >> "%SUMMARY_FILE%"
        echo.
        echo [失败] 基准测试未通过。
        set "FAILED=1"
    )
    
    popd
) else (
    echo [错误] 未找到基准目录：%dir%
    echo 状态：失败（目录不存在） >> "%SUMMARY_FILE%"
    echo. >> "%SUMMARY_FILE%"
    set "FAILED=1"
)
echo.
goto :eof

:main
call :run_benchmark "%PROJECT_ROOT%02_practice\06_benchmark" "06_benchmark_basics"
call :run_benchmark "%PROJECT_ROOT%08_concurrent_optimization" "08_concurrent_optimization"
call :run_benchmark "%PROJECT_ROOT%09_business" "09_business_optimization"
call :run_benchmark "%PROJECT_ROOT%11_escape_analysis" "11_escape_analysis"

echo ========================================
echo    基准测试汇总
echo ========================================
echo.
echo 全部结果目录：%RESULTS_DIR%
echo 汇总报告：%SUMMARY_FILE%
echo.

where benchstat >nul 2>nul
if errorlevel 1 (
    echo 对比性能结果可安装 benchstat：
    echo   go install golang.org/x/perf/cmd/benchstat@latest
    echo   benchstat old.txt new.txt
)

endlocal & if "%FAILED%"=="1" exit /b 1
exit /b 0
