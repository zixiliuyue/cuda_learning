# CUDA 进阶专题：TensorRT 图优化器与 Tactic 引擎内幕

> **前置基础**：FC+ReLU 手写融合与 Softmax 数值稳定见 [./README.md](./README.md)。本文深入 TensorRT 编译与运行期内幕：**垂直/水平层融合**、**Myelin JIT 微内核**、**Timing Cache 与 Tactic 选核**、**引擎序列化硬件/版本绑定**，以及 TRT 10 的 **Strong Typing vs Strict Types**。

---

## 1. 图优化器：垂直融合、水平融合与内存着色

```
【垂直融合 Vertical】                       【水平融合 Horizontal (Inception / QKV)】
  Conv2D ─► BN(折叠进权重) ─► Bias ─► ReLU    X ─┬─► 1x1 Conv(Wq) ─┐
                  ▼                              ├─► 1x1 Conv(Wk) ─┼─► Concat
          [单 Kernel: CBR]                       └─► 1x1 Conv(Wv) ─┘
     省去 3 次中间 Tensor 显存往返!                      ▼
                                              [单次大 GEMM + 零拷贝 Concat]
```

同时执行常量折叠、冗余 `Reshape/Transpose` 抵消、Zero-Copy `Concat`，并按激活生命周期做图着色复用显存池，大幅压缩推理显存峰值。

---

## 2. Myelin JIT：动态子图代码生成引擎

面对 Transformer 碎片算子（`LayerNorm`、`RoPE`、`SiLU*Gate`、`Residual Add`），固定白名单融合模板已力不从心。TensorRT 内置 **Myelin JIT**：自动捕获连续 Pointwise/Reduction/Transpose 子图，动态生成专属 PTX/CUBIN 微内核，在寄存器内一站式跑完，消灭碎片 Kernel 启动风暴（Nsight 中名为 `ForeignNode` / `__myl_` 即其产物）。

---

## 3. Tactic 自动选核、Workspace 与 Timing Cache

TensorRT 会从 `CUBLAS`、`CUBLAS_LT`、`CUDNN`、`EDGE_MASK_CONVOLUTIONS` 等 **TacticSource** 枚举候选实现，在目标 GPU 上**实测耗时并择优固化**：

| 构建项 | 底层作用 | 工程调优建议 |
|---|---|---|
| `MemoryPoolType::kWORKSPACE` | 单层 Tactic 可用临时显存上限 | 勿给过小（建议 ≥1~4GB），否则 Winograd / Split-K 最快核被剪枝 |
| `ITimingCache` | 持久化 `(算子签名, 形状, 精度, GPU) → 耗时` | **构建提速 3x~10x**，跨迭代/CI 复用并消除选核抖动 |
| `BuilderOptimizationLevel` (0~5) | 默认 3；4~5 扩大搜索空间 | 线上核心模型设 4~5（推理常再快 3%~10%）；调试设 0~2 |

```cpp
auto cache = config->createTimingCache(blob.data(), blob.size());
config->setTimingCache(*cache, /*ignoreMismatch=*/false);
config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 4ULL << 30);
config->setBuilderOptimizationLevel(4); // 构建后将 cache->serialize() 落盘复用
```

---

## 4. 引擎序列化绑定与 Strong Typing（TRT 10 变革）

- **硬件与版本强绑定**：`.engine` 固化了当前 SM 架构 CUBIN 与 Tactic 调度表，默认不可跨卡/跨版本加载。跨代需开 `HardwareCompatibilityLevel::kAMPERE_PLUS`（约损 5%~15% 性能换兼容）；跨 TRT 版本需开 `BuilderFlag::kVERSION_COMPATIBLE` + Lean Runtime。

| 精度模式 | 开启方式 | 语义与适用场景 |
|---|---|---|
| **Weak Typing（旧 `kSTRICT_TYPES`）** | 全局 `kFP16`/`kINT8` + 约束标志 | 编译器按速度自由插入隐式 `Cast`，敏感层易被静默降精度溢出（已逐步废弃） |
| **Strong Typing（TRT 10 标准）** | `kSTRONGLY_TYPED` | **禁用全局精度标志！** 每条边类型完全由 ONNX 显式 `Cast` / `Q-DQ` 严格决定，LLM/ViT 必备 |

---

## 5. 工程坑与面试深挖 Q&A

- **高频工程坑**：① Dynamic Shapes 把极宽 `(min, opt, max)` 塞进单 Profile 导致大尺寸次优（应按流量建多个 `OptimizationProfile`）；② 构建期同机跑其他 GPU 任务导致实测噪声选出劣质 Tactic 永久固化；③ 新版统一用 **`enqueueV3(stream)`** 支持异步动态形状与 CUDA Graph。
- **Q1：为何同一 ONNX 两次不带 Timing Cache 构建，推理延迟会波动 1%~3%？**
  A：候选 Tactic 真机实测耗时接近，受瞬时温度/频率抖动影响可能选出不同 Tactic；锁频 + 固定 `ITimingCache` 可实现确定性构建。
- **Q2：动态 Batch/变长序列如何配合 CUDA Graph？**
  A：采用 **桶化捕获（Bucketed CUDA Graphs）**：为典型档位（如 `B=1,2,4,8,16`）预捕获多张 Graph，运行期向上 Padding 到最近档位直接 `cudaGraphLaunch`。
- **Q3：为何 TRT 10 主推显式 Q/DQ + Strong Typing 而非旧版隐式 INT8 Calibrator？**
  A：显式 Q/DQ 将量化位置变成图契约，精确保护 Attention Softmax / LayerNorm 不掉点并与 QAT 对齐，再由图优化器传播融合进真正的 INT8/FP8 Tensor Core 算子。

---

**关联学习**：[Day 13 cuBLASLt](../day13_cublas/README.md) · [Day 59 量化基础](../day59_quant_basics/README.md) · [Day 65 TensorRT 深度实践](../day65_tensorrt_deep/README.md) · [Day 92 CUDA Graph](../day92_cuda_graph/README.md)
