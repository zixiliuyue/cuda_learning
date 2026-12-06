# CUDA 进阶专题：NVCC 编译管线与 PTX / SASS 机制

> **本篇定位**：[Day 01 README](./README.md) 介绍了主机/设备代码划分与基础编译运行；本专题深入剖析 `nvcc` 异构编译管线、虚拟指令集 PTX 与硬件机器码 SASS 的分工、Fatbin 向前兼容与 JIT 缓存机制，以及 CUDA 13 面向 `sm_75+` 与 Blackwell 的架构演进。  
> **关联阅读**：[Day 01 README](./README.md) · [Day 02 GPU 架构问答](../day02_vector_add/CUDA-GPU架构核心概念问答总结.md) · [Day 05 硬件参数与算账](../day05_device_query/CUDA-进阶专题-GPU硬件参数与理论性能算账.md) · [Day 08 寄存器与 Occupancy](../day08_occupancy/CUDA-专题-寄存器分配与Occupancy深度权衡.md)

---

## 一、NVCC 异构编译管线全景

`.cu` 源文件同时混排了 CPU 代码与 GPU Kernel，`nvcc` 并非单一编译器，而是一个**编译驱动器（Compiler Driver）**，负责将源码拆分为 Host 与 Device 两条编译路径，最终再将设备二进制封装进主机目标文件：

```text
                          main.cu (异构源码)
                                 │
                       [cudafe++ 前端分离]
                      ┌──────────┴──────────┐
                      ▼                     ▼
             Host C++ (.ii/.cpp)    Device C++ (.cudafe1.gpu)
                      │                     │
                      │             [cicc (LLVM/NVVM 优化)]
                      │                     ▼
                      │               PTX 虚拟汇编 (.ptx)
                      │                     │
                      │             [ptxas 后端汇编与寄存器分配]
                      │                     ▼
                      │              CUBIN / SASS (.cubin)
                      │                     │
                      │             [fatbinary 打包 PTX+CUBIN]
                      │                     ▼
                      │               Fatbin (.fatbin.c)
                      └──────────┬──────────┘
                                 ▼
                   [Host 编译器: cl.exe / g++ / clang++]
                                 ▼
                    Host Object (.obj / .o，内嵌 Fatbin)
                                 ▼
                       [nvlink + Host Linker]
                                 ▼
                         最终可执行文件 / .so
```

> **工程细节**：开启可分离编译（`-rdc=true`，如 [Day 12 动态并行](../day12_dynamic_parallel/README.md) 或跨 `.cu` 文件调用 `__device__` 函数）时，必须引入 `nvlink` 对多个设备端目标文件执行设备链接（Device Link），这会阻断部分跨函数内联优化，增加寄存器压力。

---

## 二、PTX 虚拟 ISA vs SASS 原生机器码

CUDA 实现“一次编译、多代 GPU 运行”的核心在于两层指令集抽象：

| 对比维度 | PTX (Parallel Thread Execution) | SASS (Streaming Assembler) |
| :--- | :--- | :--- |
| **抽象层级** | 平台无关的**虚拟汇编 ISA**（类似 JVM 字节码） | 绑定具体微架构的**物理机器码**（如 `sm_90`、`sm_120`） |
| **寄存器模型** | **无限虚拟寄存器**（`%r1`, `%f42`），SSA 风格 | **有限物理寄存器**（`R0~R254`），严格受每 SM 65536 寄存器约束 |
| **指令调度** | 不含硬件发射槽位、控制码与 Stall 计数 | 含完整 Control Code（Stall cycles、Barrier、Yield、Reuse 缓存位） |
| **兼容性** | **向前兼容**（低版本 PTX 可由高版本驱动 JIT 到新架构） | **不跨代兼容**（`sm_89` 的 SASS 无法在 `sm_120` 上直接执行） |
| **生成阶段** | `cicc`（前端优化、循环展开、内联、死代码消除） | `ptxas`（物理寄存器分配、Spill 决策、指令重排） |

### 生产排查利器：`cuobjdump` 与 `nvdisasm`

当你怀疑编译器未生成预期向量化指令（如 `LDG.E.128`）或发生了寄存器溢出时，直接反汇编 Fatbin：

```bash
# 1. 查看可执行文件中打包了哪些架构的 ELF(SASS) 与 PTX
cuobjdump --list-elf ./app
cuobjdump --list-ptx ./app

# 2. 导出 PTX（观察高层优化与存储空间限定符）
cuobjdump --dump-ptx ./app > app.ptx

# 3. 导出 SASS（观察真实物理指令、LDG.128、FFMA、STL/LDL 寄存器溢出）
cuobjdump --dump-sass ./app > app.sass
```

---

## 三、Fatbin 向前兼容与 JIT 缓存机制

Fatbin（胖二进制）是一个容器，可以同时塞入**多套不同架构的 CUBIN（SASS）**以及**至少一份 PTX**：

1. **精确匹配（最快）**：运行时 CUDA Driver 检查当前 GPU 的 Compute Capability（如 `sm_120`），若 Fatbin 中已有 `sm_120` 的 SASS，直接加载，**零 JIT 延迟**。
2. **PTX JIT 回退（向前兼容）**：若 Fatbin 中只有 `compute_89` 的 PTX 而无 `sm_120` 的 SASS，驱动内置的 `ptxas` 会在程序首次启动 Kernel 时将其即时编译（JIT）为 `sm_120` 的 SASS。
3. **JIT 磁盘缓存**：为避免每次进程启动都重新编译（大模型算子库 JIT 可能耗费数十秒），驱动会将编译产物落盘缓存。

```bash
# Linux 默认缓存路径：~/.nv/ComputeCache
# Windows 默认路径：%APPDATA%\NVIDIA\ComputeCache
export CUDA_CACHE_MAXSIZE=2147483648   # 调大缓存上限至 2GB（默认仅 256MB，大型 PyTorch/CUTLASS 极易淘汰）
export CUDA_FORCE_PTX_JIT=1            # 强制忽略 Fatbin 中的 SASS，仅从 PTX JIT（验证向前兼容性的黄金开关）
```

> **实战陷阱**：若编译时未将 PTX 打包进 Fatbin（只编了 `sm_86` SASS），该二进制在 RTX 5060 Ti（`sm_120`）上运行将直接抛出 `cudaErrorNoKernelImageForDevice (209)`！

---

## 四、`-arch` vs `-gencode` 与 CUDA 13 架构演进

理解虚拟架构 `compute_XY`（决定 **PTX 特性级别**）与真实架构 `sm_XY`（决定 **SASS 目标硬件**）是写好 `CMakeLists.txt` 的前提：

| 编译参数写法 | 实际展开含义 | 适用场景与隐患 |
| :--- | :--- | :--- |
| `-arch=sm_89` | 生成 `compute_89` PTX **且** `sm_89` SASS（两者都塞入 Fatbin） | 单机开发便捷，支持 `sm_89` 原生跑及未来卡 JIT |
| `-arch=native` | 自动探测本机 GPU 并等同于 `-arch=sm_<本机>` | 本机实验首选，CI/分发环境禁止使用 |
| `-gencode arch=compute_80,code=sm_80` | **仅生成** `sm_80` SASS，**不含 PTX** | 体积小、保护 PTX 源码，但完全丧失向前兼容性 |
| `-gencode arch=compute_90,code=\"sm_90,compute_90\"` | 同时打包 `sm_90` SASS 与 `compute_90` PTX | **生产发布标准写法**：主流卡原生跑 + 新卡兜底 JIT |

### 生产级多架构发布模板

```cmake
# 为 Ampere(80/86)、Ada(89)、Hopper(90) 打包原生 SASS，并保留最高版本 PTX 兼容 Blackwell(100/120) 及未来架构
set(CMAKE_CUDA_ARCHITECTURES "80-real;86-real;89-real;90-real;120-real;120-virtual")
```

### CUDA 13 与 `sm_75+` / 架构后缀（`a` / `f`）关键变化

1. **历史架构退场（CUDA 13 起以 `sm_75+` 为基线）**：Maxwell（`sm_50/52`）、Pascal（`sm_60/61`）乃至 Volta（`sm_70`）已逐步从新版 CUDA Toolkit 的离线编译支持中移除；现代工程应默认以 Turing（`sm_75`）或 Ampere（`sm_80`）为最低基线，从而放心依赖独立线程调度（ITS）与新一代 Tensor Core 指令。
2. **架构专属后缀 `sm_90a` / `sm_100a` / `sm_120a`（Architecture-Accelerated）**：
   - 常规 `sm_90` / `compute_90` 生成的 PTX 必须保证能向前兼容未来所有架构；
   - 带 **`a` 后缀**（如 `sm_90a`、`sm_120a`）解锁**仅限该代芯片独有的硬件指令**（如 Hopper 的 `wgmma`、TMA 异步张量拷贝、Blackwell 第五代 Tensor Core 特有指令），生成的二进制**绑定具体架构，不可向后代 JIT 迁移**；
   - Blackwell / CUDA 12.9+ 引入 **`f`（Family）后缀**（如 `sm_100f`、`sm_120f`），在同家族芯片间保持兼容的同时解锁家族级特性。

---

## 五、高频面试与排查速查

| 面试/排障问题 | 核心结论 |
| :--- | :--- |
| **为什么 `-O3` 下同样源码编给 `sm_86` 和 `sm_90` 性能差异巨大？** | 即使 PTX 相同，`ptxas` 针对不同架构的发射流水线、寄存器库排布与指令吞吐模型完全不同，SASS 调度结果截然不同。 |
| **如何确认线上二进制确实命中了原生 SASS 而非慢速 JIT？** | 用 `cuobjdump --list-elf` 检查是否包含当前 GPU 的 `sm_XX`；或在启动时设置 `CUDA_CACHE_DISABLE=1` 对比冷启动时间，若暴涨则说明走了 JIT。 |
| **编译期如何提前捕获寄存器数量与溢出？** | 在 `nvcc` 中追加 `-Xptxas -v`（详见 [Day 08 寄存器专题](../day08_occupancy/CUDA-专题-寄存器分配与Occupancy深度权衡.md)）。 |
