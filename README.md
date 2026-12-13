# CUDA & AI Infra 工程知识库 — 全仓总览

> **目标硬件**：NVIDIA RTX 5060 Ti 16GB（Blackwell 架构，Compute Capability 12.x，`sm_120`）  
> **CUDA 环境**：CUDA 12.8 ~ 13.x（已在 CUDA 13.1 + Visual Studio 2022 实测编译通过）  
> **支持平台**：Windows 11（NMake / CMake / VS 2022）· WSL2 / Linux · macOS（Python / Colab）  
> **可视化文档门户**：直接双击打开 **[docs/index.html](docs/index.html)**（离线免构建、零跨域，内置「暖纸精密 / 极简工作台 / 深蓝蓝图」三套可切换主题、94 天检索与进度追踪）

---

## 仓库四大核心板块

| 板块 | 目录 | 核心内容与规模 | 入口 |
| :--- | :--- | :--- | :--- |
| **1. CUDA & AI Infra 94 天体系** | `day01_*` ~ `day94_*` | **14 个阶段 / 94 天**：Day 1–40 通用 CUDA（40 天 `.cu` + `.py` 双版）、Day 41–90 AI Infra 五大专精阶段、Day 91–94 现代硬件指令与原生 PagedAttention（4 天双版） | [基础大纲](docs/guides/CURRICULUM_01_40.md) · [进阶大纲](docs/guides/CURRICULUM_41_94.md) |
| **2. QingTian 算力调度平台** | `QingTian/` | Go 1.26 + Vue 3 / Arco Design 生产级多 GPU 调度平台：**4 个服务入口**（`apiserver`/`scheduler`/`agent`/`operator`）、**23 个内部模块**、**12 个前端视图**，支持 K8s/Volcano、DAG 工作流、防超卖账本、OIDC SSO 与计量 | [QingTian/README.md](QingTian/README.md) |
| **3. Speed-Demon 性能三部曲** | `Speed-Demon*` | **CUDA / Python / Go** 三套系统化性能优化指南（共 200+ 文件），覆盖核心原理、Benchmark、反模式警报库、排障决策树与面试真题 | [CUDA](Speed-Demon-Cuda/README.md) · [Python](Speed-Demon-Python/README.md) · [Go](Speed-Demon/README.md) |
| **4. 工程工具箱与合规基建** | `common/` · `tests/` · `docs/` | 4 个高频 Header-only CUDA 融合算子、38 个 pytest 用例、并发编译验收脚本、`docs/` 收口文档与 GitHub Actions 安全/构建 CI | [docs/index.html](docs/index.html) · [CI 配置](.github/workflows/ci.yml) |
| **5. WSL2 5060 Ti 周末训练专题** | `wsl2_5060ti_labs/` | 面向 **Win10 + WSL2 Ubuntu 24.04 + RTX 5060 Ti 16GB (`sm_120`)** 的五大实战箱：文本输出微调（Full SFT/QLoRA/DPO/VLM）、图片生成微调（SDXL/FLUX LoRA）、Mini-GPT+Triton 从零训练、Whisper 语音、ResNet/ViT/YOLO | [专题总览与环境指南](wsl2_5060ti_labs/README.md) |

---

## 仓库目录结构

```text
cuda_learning/
├── docs/                              # 统一文档中心与可视化门户
│   ├── index.html                     # 本地双击即可打开的全仓交互门户（三套主题可切换）
│   ├── data/catalog.js                # 自动扫描生成的全仓元数据（由 scripts/sync_docs_catalog.py 维护）
│   ├── assets/                        # 离线字体、Mermaid、样式与交互逻辑
│   ├── guides/                        # 收口指南：94 天大纲 / 14 阶段自检 / 速查表 / 22 条踩坑指南
│   └── compliance/                    # 依赖清单（DEPENDENCIES.md）与开源合规报告（COMPLIANCE_REPORT.md）
├── common/                            # 公共头文件（cuda_utils/timer/math/platform）+ 4 个融合 Kernel
├── day01_hello_cuda/ ... day94_paged_attention_cuda/   # 94 个独立可运行每日项目（全配 NMake/CMake）
├── wsl2_5060ti_labs/                  # Win10 WSL2 Ubuntu 24.04 + RTX 5060 Ti 16GB 周末训练实战专题（双微调+从零/语音/CV 共5个子专题）
├── QingTian/                          # 擎天 GPU 算力调度平台（Go 后端 + Agent + Operator + Vue3 前端）
├── Speed-Demon-Cuda/                  # CUDA 性能优化专题手册
├── Speed-Demon-Python/                # Python 性能优化实战指南
├── Speed-Demon/                       # Go 性能分析与调优全指南
├── tests/                             # Python 单元测试（11 个测试文件，38 个用例）
├── scripts/                           # 本地开发脚本 + sync_docs_catalog.py 文档同步防漂移脚本
├── build_all.py                       # 一键并发编译验收脚本（自动按 nvcc 版本选架构）
├── CMakeLists.txt                     # 根 CMake 配置（支持 CUDA 11/12/13 架构自适应）
└── requirements.txt                   # Python 基础依赖
```

每个 `dayXX_*` 目录均为独立项目，包含 `README.md`、`CMakeLists.txt`、`build.bat` / `build_nmake.bat` / `build.sh`、`python/*.py`，其中 Day 01–40 与 Day 91–94 同时提供原生 CUDA C++ `src/main.cu`。

---

## 快速开始与验收命令

```powershell
# 1. 打开全仓可视化文档门户（本地浏览器直接预览）
start docs\index.html

# 2. 一键并发编译全部原生 CUDA C++ 目标（自动定位 MSVC 与 nvcc 版本架构）
python build_all.py

# 3. 单独构建某一天（Windows NMake，无需切换 IDE）
cd day91_tensor_core_wmma
.\build_nmake.bat

# 4. 运行全部 Python 单元测试（38 个用例，无 GPU 时自动跳过设备用例）
python -m pytest tests/ -v

# 5. 新增 Day 或模块后，自动同步刷新 docs/data/catalog.js（防文档漂移）
python scripts/sync_docs_catalog.py

# 6. 验证 QingTian 平台后端编译与竞态测试
cd QingTian
go build ./...
go test -race ./...
```

> **CUDA 13 兼容性说明**：本项目已完整适配 CUDA 13 破坏性变更——自动淘汰 `sm_50~sm_70`（CUDA 13+ 起默认从 `sm_75` 起并包含 Blackwell `sm_120`），并将已移除的 `cudaDeviceProp` 旧字段统一替换为跨版本的 `cudaDeviceGetAttribute()` 查询。

---

## CUDA & AI Infra 94 天完整路线（14 阶段）

| 篇章 | 阶段 | 天数 | 核心主题 | 代码形态 |
| :--- | :--- | :--- | :--- | :--- |
| **第一篇：通用 CUDA** | 第 01 阶段 · 基础入门 | Day 01–05 | 执行模型、内存层次、错误处理、设备查询与基准 | CUDA C++ & Python |
| | 第 02 阶段 · 内存优化 | Day 06–12 | 共享内存 Tiling、合并访问、占用率、归约、流、动态并行 | CUDA C++ & Python |
| | 第 03 阶段 · 算法实战 | Day 13–20 | cuBLAS / cuFFT、图像滤波、排序、Scan、图 BFS、蒙特卡洛、调优 | CUDA C++ & Python |
| | 第 04 阶段 · 框架集成 | Day 21–26 | PyTorch 扩展、Numba、OpenCV CUDA、TensorRT、多 GPU、AMP | CUDA C++ & Python |
| | 第 05 阶段 · 综合项目 | Day 27–30 | N-Body、光线追踪、推理引擎雏形、阶段复盘 | CUDA C++ & Python |
| | 第 06 阶段 · 进阶专题 | Day 31–35 | Flash Attention、cuSPARSE、CUDA IPC、内存池、Nsight 分析 | CUDA C++ & Python |
| | 第 07 阶段 · Python 封装 | Day 36–38 | pybind11、ctypes、Cython 互操作工程化 | CUDA C++ & Python |
| | 第 08 阶段 · 扩展实战 | Day 39–40 | NCCL AllReduce、PyTorch CUDA Extension 前反向求导 | CUDA C++ & Python |
| **第二篇：AI Infra 专精** | 第 09 阶段 · 现代算子编程 | Day 41–47 | Triton GEMM、Autotune、Fused 算子、Triton FlashAttention | Python / Triton |
| | 第 10 阶段 · LLM 推理优化 | Day 48–58 | Decoder、KV Cache、PagedAttention、动态批处理、投机解码、迷你引擎 | Python / PyTorch |
| | 第 11 阶段 · 模型压缩部署 | Day 59–66 | PTQ / QAT、GPTQ / AWQ / SmoothQuant、剪枝蒸馏、TensorRT 深入 | Python / PyTorch |
| | 第 12 阶段 · 分布式训练 | Day 67–80 | DDP / ZeRO / TP / PP / SP / MoE / 3D 并行 / Megatron / FSDP / Overlap | Python / PyTorch |
| | 第 13 阶段 · 通信·存储·工程 | Day 81–90 | Ring AllReduce、NVLink/RDMA、CUTLASS、Checkpoint、GDS、排错与国产芯片 | Python / 工程实战 |
| **第三篇：现代硬件补强** | 第 14 阶段 · 现代硬件与审阅 | Day 91–94 | Tensor Core (`wmma`+`cp.async`)、CUDA Graph、AI 审阅排错靶场、原生 PagedAttention | CUDA C++ & Python |

---

## 文档导航中心（`docs/`）

- 🌐 **交互式全景门户**：[docs/index.html](docs/index.html)（支持 `Ctrl+K` 全局检索、按岗位路线过滤、学习进度本地勾选、离线图文阅读器及**图解与演示画廊**）
- 🎬 **交互式图解与静态架构图**：全仓已配齐 **16 套交互式动画 Slides**（如 [Day 03 内存映射演示](day03_matrix_add/day03_memory_slides.html)、[Day 04 银行冲突模拟器](day04_matrix_transpose/assets/day04_bank_conflict_slides.html)、[Day 94 原生 PagedAttention](day94_paged_attention_cuda/assets/day94_paged_attention_slides.html)）与 **10 张 SVG 架构图**，可在门户画廊或各天 `README.md` 直接打开
- 📖 **完整学习大纲**：[Day 01–40 基础大纲](docs/guides/CURRICULUM_01_40.md) · [Day 41–94 进阶与补强大纲](docs/guides/CURRICULUM_41_94.md)
- ✅ **阶段验收自检**：[14 阶段自检清单](docs/guides/STAGE_CHECKLISTS.md)
- ⚡ **速查与排错**：[CUDA API 速查表](docs/guides/CHEATSHEET.md) · [常见踩坑指南（22 条）](docs/guides/COMMON_PITFALLS.md)
- 🛡️ **合规与供应链**：[依赖与许可清单](docs/compliance/DEPENDENCIES.md) · [开源合规审计报告](docs/compliance/COMPLIANCE_REPORT.md)

---

## 公共工具与高频算子库（`common/`）

| 路径 | 功能 |
| :--- | :--- |
| `common/include/cuda_utils.h` | `CUDA_SAFE_CALL` / `CHECK_KERNEL_ERROR` 与 CUDA 12/13 兼容设备查询 |
| `common/include/timer.h` | 基于 CUDA Event 的 `GpuTimer` 与基于单调时钟的 `CpuTimer` 计时器 |
| `common/include/math_utils.h` | 数据初始化、参考对比与浮点误差检查 |
| `common/include/platform.h` | Windows / Linux / macOS 跨平台检测宏 |
| `common/cuda_kernels/softmax_kernel.cuh` | Header-only Warp 规约 Softmax 前向算子 |
| `common/cuda_kernels/layer_norm_kernel.cuh` | Header-only Layer Normalization 算子 |
| `common/cuda_kernels/gelu_kernel.cuh` | GELU 激活函数（精确版 + 近似版） |
| `common/cuda_kernels/dropout_kernel.cuh` | cuRAND 掩码 Dropout 算子 |

---

## 持续集成（CI）

仓库 [.github/workflows/ci.yml](.github/workflows/ci.yml) 在每次 `push` / `pull_request` 时自动运行：
1. **敏感信息扫描**：`QingTian/scripts/check-secrets.sh --all` + Gitleaks 全历史密钥检测。
2. **QingTian 后端校验**：Go 1.26 `go mod verify`、`go vet`、`go build`、`go test -race ./...`、`govulncheck` CVE 漏洞扫描。
3. **QingTian 前端校验**：Node 20 `npm ci`、`npm audit` 与 `npm run build`。
