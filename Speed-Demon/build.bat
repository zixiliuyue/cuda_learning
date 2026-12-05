@echo off
chcp 65001 >nul
setlocal

REM ============================================================================
REM 用途：下载 Go 模块依赖，并编译 02_practice、03_projects 下含 main.go 的示例。
REM 运行：从任意目录调用本脚本均可；脚本会先切换到自身所在的 Speed-Demon 目录。
REM 依赖：Go 已安装且 go 在 PATH 中；仓库根目录应包含 go.mod。
REM 参数：无。
REM 输出：各示例目录生成 demo.exe；失败时继续检查其他示例，最后返回非零状态。
REM 注意：go mod download 可能补充 go.sum 校验项；编译会覆盖已有的 demo.exe。
REM ============================================================================

set "PROJECT_ROOT=%~dp0"
set "BUILD_FAILED=0"

REM 从自身目录开始执行，避免调用者当前目录影响 Go 模块和相对路径解析。
pushd "%PROJECT_ROOT%"
if errorlevel 1 (
    echo [错误] 无法进入脚本目录：%PROJECT_ROOT%
    exit /b 1
)

REM 检查 Go 命令和模块清单，缺少任一项时停止后续构建。
where go >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Go，请安装 Go 并将 go.exe 加入 PATH。
    popd
    exit /b 1
)
if not exist "go.mod" (
    echo [错误] 未找到模块文件：%PROJECT_ROOT%go.mod
    popd
    exit /b 1
)

echo [1/4] Go 版本：
go version
if errorlevel 1 (
    echo [错误] 无法读取 Go 版本。
    popd
    exit /b 1
)

REM 下载 go.mod 声明的依赖；不运行 go mod tidy，避免自动重写模块清单。
echo.
echo [2/4] 下载 Go 模块依赖...
go mod download
if errorlevel 1 (
    echo [错误] Go 依赖下载失败。
    popd
    exit /b 1
)

REM 逐个编译练习目录；pushd/popd 保证每次构建都从项目根目录开始。
echo.
echo [3/4] 编译 02_practice 示例...
for /d %%D in ("%PROJECT_ROOT%02_practice\*") do (
    if exist "%%~fD\main.go" (
        echo 正在编译：%%~nxD
        pushd "%%~fD"
        if errorlevel 1 (
            echo [失败] 无法进入目录：%%~fD
            set "BUILD_FAILED=1"
        ) else (
            go build -o demo.exe main.go
            if errorlevel 1 (
                echo [失败] 编译目录：%%~fD
                set "BUILD_FAILED=1"
            )
            popd
        )
    )
)

REM 编译独立项目目录；没有 main.go 的目录会被跳过。
echo.
echo [4/4] 编译 03_projects 示例...
for /d %%D in ("%PROJECT_ROOT%03_projects\*") do (
    if exist "%%~fD\main.go" (
        echo 正在编译：%%~nxD
        pushd "%%~fD"
        if errorlevel 1 (
            echo [失败] 无法进入目录：%%~fD
            set "BUILD_FAILED=1"
        ) else (
            go build -o demo.exe main.go
            if errorlevel 1 (
                echo [失败] 编译目录：%%~fD
                set "BUILD_FAILED=1"
            )
            popd
        )
    )
)

if "%BUILD_FAILED%"=="1" (
    echo.
    echo [错误] 有示例编译失败，请查看上方输出。
    popd
    exit /b 1
)

echo.
echo [完成] 所有示例编译通过。
echo 示例运行方式：进入对应目录后执行 go run main.go。
echo pprof 示例默认地址：http://localhost:6060/debug/pprof/
popd
pause
exit /b 0
