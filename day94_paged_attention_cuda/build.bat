@echo off
chcp 65001 >nul
echo [Day 94] 正在编译 PagedAttention CUDA Kernel 示例 ...
where nvcc >nul 2>nul
if %errorlevel% neq 0 (
    echo [错误] 未找到 nvcc。请安装 CUDA Toolkit。
    exit /b 1
)
if not exist build mkdir build
cd build
cmake .. -G "Visual Studio 17 2022" -A x64
if %errorlevel% neq 0 exit /b 1
cmake --build . --config Release
if %errorlevel% neq 0 exit /b 1
echo [Day 94] 编译成功！运行: .\build\Release\paged_attention_cuda.exe
cd ..
