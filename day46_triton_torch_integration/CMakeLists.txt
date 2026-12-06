# 本项目以 Python 实现；NMake 负责生成字节码并提供运行入口。
cmake_minimum_required(VERSION 3.18)
project(day46_triton_torch_integration LANGUAGES NONE)

# 查找 Python 解释器；实际运行时依赖由原 build.bat 和 Python 程序处理。
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(PYTHON_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/python/triton_torch_integration.py")
set(PYTHON_BYTECODE "${CMAKE_CURRENT_BINARY_DIR}/triton_torch_integration.pyc")

# 将源文件编译为构建目录内的字节码，语法错误会使构建失败。
add_custom_command(OUTPUT "${PYTHON_BYTECODE}"
    COMMAND "${Python3_EXECUTABLE}" -c "import py_compile,sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)" "${PYTHON_SOURCE}" "${PYTHON_BYTECODE}"
    DEPENDS "${PYTHON_SOURCE}"
    VERBATIM)
add_custom_target(python_bytecode ALL DEPENDS "${PYTHON_BYTECODE}")

# run 目标复用现有入口，保留项目原有的依赖提示和退出码。
add_custom_target(run
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONIOENCODING=utf-8" cmd /c call "${CMAKE_CURRENT_SOURCE_DIR}/build.bat"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS python_bytecode
    USES_TERMINAL VERBATIM)
