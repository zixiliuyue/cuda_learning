@echo off
setlocal
chcp 65001 >nul

REM ============================================================================
REM 用途：[第 87 天] PyTorch 底层 — 迷你 Autograd 引擎 + Dispatcher 演示。本批处理负责启动当前目录下的 Python 演示，不执行 CUDA 编译。
REM 执行目录：脚本会先切换到自身所在目录，因此可从 PowerShell、CMD 或其他目录调用。
REM 前置条件：Windows 的 PATH 中需有 Python 3；具体依赖与 CPU/GPU 回退由目标 Python 文件负责。
REM 启动目标：python\pytorch_internals.py
REM 参数与输出：本批处理不追加参数；Python 输出直接显示在当前终端，并将退出码返回给调用方。
REM ============================================================================

REM 切换到本 BAT 所在目录，避免相对路径依赖调用方当前目录。
pushd "%~dp0"
if errorlevel 1 (
    echo [错误] 无法进入脚本目录。
    endlocal
    exit /b 1
)

REM 检查 Python 命令，缺失时返回明确的非零错误码。
where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Python，请安装 Python 3 并将 python 加入 PATH。
    popd
    endlocal
    exit /b 9009
)

echo [第 87 天] PyTorch 底层 — 迷你 Autograd 引擎 + Dispatcher 演示
echo [提示] 迷你 autograd 引擎为纯 Python，无 torch 时与手算梯度对拍（不影响学习）。
echo         如需与工业级 autograd 交叉验证：pip install torch

REM 执行示例并保存其退出码；popd 恢复调用方目录后仍返回 Python 的原始结果。
python "python\pytorch_internals.py"
set "SCRIPT_EXIT_CODE=%errorlevel%"
popd
endlocal & exit /b %SCRIPT_EXIT_CODE%
