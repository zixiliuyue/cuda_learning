@echo off
setlocal
chcp 65001 >nul

REM ============================================================================
REM 用途：[第 46 天] Triton 接入 PyTorch (autograd.Function) 演示。本批处理负责启动当前目录下的 Python 演示，不执行 CUDA 编译。
REM 执行目录：脚本会先切换到自身所在目录，因此可从 PowerShell、CMD 或其他目录调用。
REM 前置条件：Windows 的 PATH 中需有 Python 3；具体依赖与 CPU/GPU 回退由目标 Python 文件负责。
REM 启动目标：python\triton_torch_integration.py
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

echo [第 46 天] Triton 接入 PyTorch (autograd.Function) 演示
echo [提示] Triton 官方主要支持 Linux，Windows 建议使用 WSL2 + NVIDIA GPU。
echo         无 Triton/GPU 时将用 PyTorch-CPU autograd 演示梯度校验（不影响学习）。

REM 执行示例并保存其退出码；popd 恢复调用方目录后仍返回 Python 的原始结果。
python "python\triton_torch_integration.py"
set "SCRIPT_EXIT_CODE=%errorlevel%"
popd
endlocal & exit /b %SCRIPT_EXIT_CODE%
