@echo off
chcp 65001 >nul
REM ============================================================================
REM 用途：执行 Go 编译、vet、格式检查、可选 lint 与模块缓存校验。
REM 参数：无；从 Speed-Demon 根目录递归检查 Go 源文件。
REM 依赖：Go；golint 和 staticcheck 为可选工具，未安装时标记跳过。
REM 输出与副作用：覆盖 check_results.log，写入 Go 缓存和临时格式报告；临时报告结束后删除。
REM 依赖影响：不运行 go mod tidy；Go 检查如需补齐缺少的校验信息，可能更新 go.sum。
REM ============================================================================

setlocal EnableExtensions EnableDelayedExpansion

echo ========================================
echo    Speed-Demon Code Quality Checks
echo ========================================
echo.

set "PROJECT_ROOT=%~dp0"
set "LOG_FILE=%PROJECT_ROOT%check_results.log"
set "FORMAT_FILE=%TEMP%\speed_demon_gofmt_%RANDOM%_%RANDOM%.tmp"

echo 项目目录：%PROJECT_ROOT%
echo 检查日志：%LOG_FILE%
echo.

echo # 代码质量检查结果 > "%LOG_FILE%"
echo 生成时间：%date% %time% >> "%LOG_FILE%"
for /f "tokens=*" %%v in ('go version') do echo Go 版本：%%v >> "%LOG_FILE%"
echo. >> "%LOG_FILE%"

set "TOTAL_CHECKS=0"
set "PASSED_CHECKS=0"
set "FAILED_CHECKS=0"

REM Go 是后续全部检查的基础依赖；缺失时立即停止，避免生成误导性的检查日志。
where go >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Go，请先安装 Go 并配置 PATH。
    exit /b 1
)

goto :main

:run_check
set "name=%~1"
set "cmd=%~2"
set "description=%~3"

set /a "TOTAL_CHECKS+=1"

echo ----------------------------------------
echo 正在检查：%name%
echo 检查说明：%description%
echo 命令：%cmd%
echo ----------------------------------------

echo ## %name% >> "%LOG_FILE%"
echo %description% >> "%LOG_FILE%"
echo ``` >> "%LOG_FILE%"

%cmd% >> "%LOG_FILE%" 2>&1
if !errorlevel! equ 0 (
    set /a "PASSED_CHECKS+=1"
    echo [通过] %name%
    echo 状态：通过 >> "%LOG_FILE%"
) else (
    echo [失败] %name%
    echo 状态：失败 >> "%LOG_FILE%"
    set /a "FAILED_CHECKS+=1"
)

echo ``` >> "%LOG_FILE%"
echo. >> "%LOG_FILE%"
echo.
goto :eof

:main
cd /d "%PROJECT_ROOT%"

call :run_check "Go 编译" "go build ./..." "检查所有 Go 包能否正常编译"

call :run_check "Go Vet" "go vet ./..." "检查可疑构造和常见错误"

echo ## Go 格式检查 >> "%LOG_FILE%"
echo 列出未经过 gofmt 格式化的 Go 文件 >> "%LOG_FILE%"
echo ``` >> "%LOG_FILE%"
type nul > "%FORMAT_FILE%"
for /r "%PROJECT_ROOT%" %%F in (*.go) do gofmt -l "%%~fF" >> "%FORMAT_FILE%" 2>&1
type "%FORMAT_FILE%" >> "%LOG_FILE%"
for %%Z in ("%FORMAT_FILE%") do if %%~zZ equ 0 (
    echo [通过] Go 文件格式正确。
    echo 状态：通过 >> "%LOG_FILE%"
    set /a "PASSED_CHECKS+=1"
) else (
    echo [失败] 发现未格式化的 Go 文件，详情见日志。
    echo 状态：失败，存在未格式化文件 >> "%LOG_FILE%"
    set /a "FAILED_CHECKS+=1"
)
del /q "%FORMAT_FILE%" >nul 2>&1
echo ``` >> "%LOG_FILE%"
echo. >> "%LOG_FILE%"
set /a "TOTAL_CHECKS+=1"

where golint >nul 2>nul
if !errorlevel! equ 0 (
    echo ## Go Lint >> "%LOG_FILE%"
    echo ``` >> "%LOG_FILE%"
    golint ./... >> "%LOG_FILE%" 2>&1
    if !errorlevel! equ 0 (
        echo [通过] golint 检查完成。
        echo 状态：通过 >> "%LOG_FILE%"
        set /a "PASSED_CHECKS+=1"
    ) else (
        echo [失败] golint 检查未通过。
        echo 状态：失败 >> "%LOG_FILE%"
        set /a "FAILED_CHECKS+=1"
    )
    echo ``` >> "%LOG_FILE%"
    echo. >> "%LOG_FILE%"
    set /a "TOTAL_CHECKS+=1"
) else (
    echo [跳过] 未安装 golint。
    echo ## Go Lint ^(SKIPPED^) >> "%LOG_FILE%"
    echo golint not installed. Install with: go install golang.org/x/lint/golint@latest >> "%LOG_FILE%"
    echo. >> "%LOG_FILE%"
    set /a "TOTAL_CHECKS+=1"
)

where staticcheck >nul 2>nul
if !errorlevel! equ 0 (
    echo ## StaticCheck >> "%LOG_FILE%"
echo 执行进阶静态分析 >> "%LOG_FILE%"
    echo ``` >> "%LOG_FILE%"
    staticcheck ./... >> "%LOG_FILE%" 2>&1
    if !errorlevel! equ 0 (
        echo [通过] staticcheck 检查完成。
        echo 状态：通过 >> "%LOG_FILE%"
        set /a "PASSED_CHECKS+=1"
    ) else (
        echo [失败] staticcheck 检查未通过。
        echo 状态：失败 >> "%LOG_FILE%"
        set /a "FAILED_CHECKS+=1"
    )
    echo ``` >> "%LOG_FILE%"
    echo. >> "%LOG_FILE%"
    set /a "TOTAL_CHECKS+=1"
) else (
    echo [跳过] 未安装 staticcheck。
    echo ## StaticCheck ^(SKIPPED^) >> "%LOG_FILE%"
    echo staticcheck not installed. Install with: go install honnef.co/go/tools/cmd/staticcheck@latest >> "%LOG_FILE%"
    echo. >> "%LOG_FILE%"
    set /a "TOTAL_CHECKS+=1"
)

call :run_check "Go 模块校验" "go mod verify" "只读检查已下载依赖缓存的完整性"

echo.
echo ========================================
echo    检查汇总
echo ========================================
echo.
echo 通过：!PASSED_CHECKS! / !TOTAL_CHECKS!
echo 失败：!FAILED_CHECKS!
echo.

if !FAILED_CHECKS! equ 0 (
    echo [完成] 所有必需检查均已通过。
) else (
    echo [失败] 存在未通过项，请查看日志：%LOG_FILE%
)

echo.
echo 完整日志：%LOG_FILE%
echo.

echo 安装可选检查工具的命令：
echo   go install golang.org/x/lint/golint@latest
echo   go install honnef.co/go/tools/cmd/staticcheck@latest
echo.

endlocal & exit /b %FAILED_CHECKS%
