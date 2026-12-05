@echo off
chcp 65001 >nul
REM ============================================================================
REM 用途：构建并启动 Go Web 示例，探测 API/pprof 端点，然后运行基准测试。
REM 参数：无；服务默认监听 localhost:8080，路径均相对脚本目录。
REM 依赖：Go、curl，以及项目中的检查和基准脚本。
REM 输出与副作用：生成 demo_service.exe 并启动后台服务；服务会在脚本结束后继续运行。
REM 注意：如需停止服务，只能依据本脚本记录的 PID 操作，不能按进程名全局结束。
REM ============================================================================

setlocal enabledelayedexpansion

echo ========================================
echo    Speed-Demon 完整演示
echo ========================================
echo.

set "PROJECT_ROOT=%~dp0"
set "DEMO_DIR=%PROJECT_ROOT%03_projects\01_web_service"
set "DEMO_PID="
set "SCRIPT_EXIT=0"

cd /d "%PROJECT_ROOT%"

echo 步骤 1：运行代码质量检查...
echo ----------------------------------------
if exist "%PROJECT_ROOT%run_all_checks.bat" (
    call "%PROJECT_ROOT%run_all_checks.bat"
    if errorlevel 1 (
        echo [错误] 代码质量检查未通过，停止后续演示。
        set "SCRIPT_EXIT=1"
        goto :end
    )
) else (
    echo 正在运行 go build ./...
    go build ./...
    if errorlevel 1 (
        echo [错误] Go 编译失败。
        set "SCRIPT_EXIT=1"
        goto :end
    )
    echo 正在运行 go vet ./...
    go vet ./...
    if errorlevel 1 (
        echo [错误] go vet 检查失败。
        set "SCRIPT_EXIT=1"
        goto :end
    )
)
echo.

echo 步骤 2：编译 Web 服务...
echo ----------------------------------------
cd /d "%DEMO_DIR%"
go build -o demo_service.exe main.go
if !errorlevel! equ 0 (
    echo [通过] Web 服务编译成功。
) else (
    echo [错误] Web 服务编译失败。
    set "SCRIPT_EXIT=1"
    goto :end
)
echo.

echo 步骤 3：在端口 8080 启动 Web 服务...
echo ----------------------------------------
REM 直接启动本次构建的服务并记录 PID，避免之后误匹配其他同名进程。
for /f "delims=" %%P in ('powershell.exe -NoProfile -Command "$p = Start-Process -FilePath '%DEMO_DIR%\demo_service.exe' -WorkingDirectory '%DEMO_DIR%' -WindowStyle Hidden -PassThru; $p.Id"') do set "DEMO_PID=%%P"
if not defined DEMO_PID (
    echo [错误] 无法启动 Web 服务。
    set "SCRIPT_EXIT=1"
    goto :end
)
timeout /t 3 /nobreak >nul

tasklist /FI "PID eq !DEMO_PID!" /FO CSV /NH | findstr /c:"!DEMO_PID!" >nul
if !errorlevel! equ 0 (
    echo [通过] Web 服务已运行，PID：!DEMO_PID!
) else (
    echo [错误] Web 服务启动后立即退出。
    set "SCRIPT_EXIT=1"
    goto :end
)
echo.

echo 步骤 4：检查 API 接口...
echo ----------------------------------------
where curl >nul 2>nul
if !errorlevel! equ 0 (
    echo 正在检查 GET /health...
    curl --fail --silent --show-error "http://localhost:8080/health"
    if errorlevel 1 set "SCRIPT_EXIT=1"
    echo.
    
    echo 正在检查 GET /metrics...
    curl --fail --silent --show-error "http://localhost:8080/metrics"
    if errorlevel 1 set "SCRIPT_EXIT=1"
    echo.
    
    echo 正在检查 POST /api/data...
    curl --fail --silent --show-error -X POST "http://localhost:8080/api/data" -H "Content-Type: application/json" -d "{\"test\": \"data\"}"
    if errorlevel 1 set "SCRIPT_EXIT=1"
    echo.
) else (
    echo [跳过] 未找到 curl，无法检查 API 接口。
    set "SCRIPT_EXIT=1"
)
echo.

echo 步骤 5：采集 pprof 性能数据...
echo ----------------------------------------
where curl >nul 2>nul
if !errorlevel! equ 0 (
    echo 正在采集 CPU 数据（5 秒）...
    curl --fail --silent --show-error "http://localhost:8080/debug/pprof/profile?seconds=5" > NUL
    if !errorlevel! equ 0 (
        echo [通过] CPU 数据采集完成。
    ) else (
        echo [警告] CPU 数据接口不可用。
        set "SCRIPT_EXIT=1"
    )
    
    echo 正在采集堆内存数据...
    curl --fail --silent --show-error "http://localhost:8080/debug/pprof/heap" > NUL
    if !errorlevel! equ 0 (
        echo [通过] 堆内存数据采集完成。
    ) else (
        echo [警告] 堆内存数据接口不可用。
        set "SCRIPT_EXIT=1"
    )
    
    echo 正在采集 goroutine 数据...
    curl --fail --silent --show-error "http://localhost:8080/debug/pprof/goroutine" > NUL
    if !errorlevel! equ 0 (
        echo [通过] goroutine 数据采集完成。
    ) else (
        echo [警告] goroutine 数据接口不可用。
        set "SCRIPT_EXIT=1"
    )
) else (
    echo [跳过] 未找到 curl，无法采集 pprof 数据。
    set "SCRIPT_EXIT=1"
)
echo.

echo 步骤 6：运行基准测试...
echo ----------------------------------------
cd /d "%PROJECT_ROOT%"
if exist "%PROJECT_ROOT%run_all_benchmarks.bat" (
    call "%PROJECT_ROOT%run_all_benchmarks.bat"
if errorlevel 1 set "SCRIPT_EXIT=1"
) else (
    echo [错误] 未找到基准测试脚本。
    set "SCRIPT_EXIT=1"
)
echo.

echo ========================================
echo    演示流程结束
echo ========================================
echo.
echo 本流程包含：
echo   1. Go 编译、vet 和格式检查
echo   2. Web 服务启动与 API 检查
echo   3. pprof CPU、堆内存和 goroutine 数据采集
echo   4. 基准测试
echo.
echo 查看性能数据的命令：
echo   go tool pprof -http=:8081 http://localhost:8080/debug/pprof/heap
echo   go tool trace http://localhost:8080/debug/pprof/trace?seconds=10
echo.
echo Web 服务会在本脚本结束后继续运行。
echo 仅停止本脚本启动的服务，可执行：taskkill /PID !DEMO_PID! /T /F
echo.

:end
endlocal & exit /b %SCRIPT_EXIT%
