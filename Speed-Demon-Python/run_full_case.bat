@echo off
chcp 65001 >nul
REM ============================================================================
REM 用途：安装 Flask/requests，启动 v1_bad 和 v2_good 本地服务并运行对比压测。
REM 参数：无；两个服务分别监听 5000、5001 端口，目录以脚本位置为基准。
REM 依赖：Python、pip、两个示例 app.py 和 loadtest.py。
REM 输出与副作用：会安装依赖、启动后台服务并发起压测请求。
REM 清理：只记录并停止本脚本启动的服务 PID，不结束其他 Python 进程。
REM ============================================================================

setlocal enabledelayedexpansion

for /F "delims=#" %%E in ('"prompt #$E# & for %%E in (1) do rem"') do set "ESC=%%E"

set "RED=%ESC%[91m"
set "GREEN=%ESC%[92m"
set "YELLOW=%ESC%[93m"
set "BLUE=%ESC%[94m"
set "MAGENTA=%ESC%[95m"
set "CYAN=%ESC%[96m"
set "WHITE=%ESC%[97m"
set "RESET=%ESC%[0m"

set "SCRIPT_DIR=%~dp0"
set "V1_DIR=%SCRIPT_DIR%10_full_case\v1_bad"
set "V2_DIR=%SCRIPT_DIR%10_full_case\v2_good"
set "V1_PID="
set "V2_PID="
set "SCRIPT_EXIT=0"
cd /d "%SCRIPT_DIR%"

echo.
echo %MAGENTA%========================================================================%RESET%
echo %MAGENTA%=%RESET%   %CYAN%完整案例对比 - v1_bad vs v2_good%RESET%                   %MAGENTA%=%RESET%
echo %MAGENTA%========================================================================%RESET%
echo.

if exist "venv" (
    echo %CYAN%- 激活虚拟环境...%RESET%
    call venv\Scripts\activate.bat
)

echo %BLUE%[1/5]%RESET% %YELLOW%检查依赖...%RESET%
pip install flask requests --quiet 2>nul
if errorlevel 1 (
    echo [错误] Flask 或 requests 安装失败。
    set "SCRIPT_EXIT=1"
    goto :end
)
echo %GREEN%OK - 依赖检查完成%RESET%
echo.

echo %BLUE%[2/5]%RESET% %YELLOW%启动 v1_bad 服务 (端口 5000)...%RESET%
REM 用 PowerShell 以隐藏窗口启动服务，并保存该进程的 PID 供精确清理。
for /f "delims=" %%P in ('powershell.exe -NoProfile -Command "$p = Start-Process -FilePath 'python' -ArgumentList 'app.py' -WorkingDirectory '%V1_DIR%' -WindowStyle Hidden -PassThru; $p.Id"') do set "V1_PID=%%P"
if not defined V1_PID (
    echo [错误] v1_bad 服务未能启动。
    set "SCRIPT_EXIT=1"
    goto :end
)
timeout /t 3 /nobreak > nul
tasklist /FI "PID eq %V1_PID%" /FO CSV /NH | findstr /c:"%V1_PID%" >nul
if errorlevel 1 (
    echo [错误] v1_bad 服务启动后已退出。
    set "SCRIPT_EXIT=1"
    goto :end
)
echo %GREEN%OK - v1_bad 服务已启动%RESET%
echo.

echo %BLUE%[3/5]%RESET% %YELLOW%启动 v2_good 服务 (端口 5001)...%RESET%
for /f "delims=" %%P in ('powershell.exe -NoProfile -Command "$p = Start-Process -FilePath 'python' -ArgumentList 'app.py' -WorkingDirectory '%V2_DIR%' -WindowStyle Hidden -PassThru; $p.Id"') do set "V2_PID=%%P"
if not defined V2_PID (
    echo [错误] v2_good 服务未能启动。
    set "SCRIPT_EXIT=1"
    goto :end
)
timeout /t 3 /nobreak > nul
tasklist /FI "PID eq %V2_PID%" /FO CSV /NH | findstr /c:"%V2_PID%" >nul
if errorlevel 1 (
    echo [错误] v2_good 服务启动后已退出。
    set "SCRIPT_EXIT=1"
    goto :end
)
echo %GREEN%OK - v2_good 服务已启动%RESET%
echo.

echo %BLUE%[4/5]%RESET% %YELLOW%等待服务就绪...%RESET%
timeout /t 2 /nobreak > nul
echo %GREEN%OK - 服务就绪%RESET%
echo.

echo %BLUE%[5/5]%RESET% %YELLOW%开始运行压测对比...%RESET%
echo.
cd 10_full_case
python loadtest.py --compare
if errorlevel 1 set "SCRIPT_EXIT=1"
cd /d "%SCRIPT_DIR%"

echo.
echo %CYAN%正在停止服务...%RESET%
:end
REM 只停止此脚本启动并记录的服务 PID，避免结束用户其他 Python 程序。
if defined V1_PID taskkill /PID %V1_PID% /T /F >nul 2>&1
if defined V2_PID taskkill /PID %V2_PID% /T /F >nul 2>&1
if "%SCRIPT_EXIT%"=="0" (
    echo.
    echo %GREEN%========================================================================%RESET%
    echo %GREEN%=%RESET%   完整案例对比完成！
    echo %GREEN%========================================================================%RESET%
    echo.
    echo [INFO] 两个服务已由本脚本清理。
) else (
    echo [错误] 流程未完成；本脚本启动的服务已清理。
)
endlocal & exit /b %SCRIPT_EXIT%
