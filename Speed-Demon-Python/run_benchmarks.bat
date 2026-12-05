@echo off
chcp 65001 >nul
REM ============================================================================
REM 用途：安装 pytest-benchmark、numpy、numba 并运行 08_benchmarks 基准套件。
REM 参数：无；脚本在自身目录查找虚拟环境和基准目录。
REM 依赖：Python、pip 和 08_benchmarks/run_all_benchmarks.py。
REM 输出与副作用：下载或更新 Python 包，并执行实际基准测试。
REM 结果：依据 Python 脚本退出码显示成功/失败，并传递相应退出码。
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
set "EXIT_CODE=0"
cd /d "%SCRIPT_DIR%"

echo.
echo %MAGENTA%========================================================================%RESET%
echo %MAGENTA%=%RESET%   %CYAN%运行所有 Benchmark - 性能测试套件%RESET%                %MAGENTA%=%RESET%
echo %MAGENTA%========================================================================%RESET%
echo.

if exist "venv" (
    echo %CYAN%- 激活虚拟环境...%RESET%
    call venv\Scripts\activate.bat
)

echo %BLUE%[1/2]%RESET% %YELLOW%检查依赖...%RESET%
python -m pip install pytest-benchmark numpy numba --quiet
if errorlevel 1 (
    echo [错误] Python 依赖安装失败。
    set "EXIT_CODE=1"
    goto :finish
)
echo %GREEN%OK - 依赖检查完成%RESET%
echo.

echo %BLUE%[2/2]%RESET% %YELLOW%开始运行基准测试...%RESET%
echo.

if not exist "08_benchmarks
un_all_benchmarks.py" (
    echo [错误] 未找到 08_benchmarks
un_all_benchmarks.py。
    set "EXIT_CODE=1"
    goto :finish
)
pushd "08_benchmarks"
if errorlevel 1 (
    echo [错误] 无法进入基准测试目录。
    set "EXIT_CODE=1"
    goto :finish
)
python run_all_benchmarks.py
if errorlevel 1 set "EXIT_CODE=1"
popd

echo.
if %EXIT_CODE% equ 0 (
    echo %GREEN%========================================================================%RESET%
    echo %GREEN%=%RESET%   基准测试运行完成！
    echo %GREEN%========================================================================%RESET%
) else (
    echo %RED%========================================================================%RESET%
    echo %RED%=%RESET%   基准测试运行失败，请查看上方错误
    echo %RED%========================================================================%RESET%
)
echo.
goto :finish

:finish
endlocal & exit /b %EXIT_CODE%
