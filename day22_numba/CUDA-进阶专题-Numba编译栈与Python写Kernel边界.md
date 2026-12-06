# CUDA 进阶专题：Numba 编译栈与 Python 写 Kernel 边界

> **前置基础**：`@cuda.jit` 关键字映射、设备函数与事件计时见 [./README.md](./README.md)。本文剖析 Numba 从 Python 字节码到 CUBIN 的完整编译栈、冷启动与磁盘缓存、`__cuda_array_interface__` 零拷贝互操作，以及 Numba 相对 Triton 与 CUDA C++ 的能力天花板。

---

## 1. Numba CUDA 六级编译栈

Numba 是面向 Python 数值子集的静态类型编译器，首次按实参精确类型特化编译：

```
Python Func ─► Bytecode ─► Numba IR (SSA) ─► [Type Inference]
           ─► LLVM IR ─► NVVM ─► PTX (inspect_ptx()可见) ─► Driver JIT CUBIN ─► cuLaunchKernel
```

- **类型特化**：`float32` vs `float64`、连续 vs 非连续切片都会触发独立重编译。
- **底层审查**：`kernel.inspect_ptx(sig)` 可直接在 Python 内检查 PTX 寄存器数与 Local Memory Spill。

---

## 2. 冷启动优化：显式签名与磁盘缓存

冷编译单个复杂 Kernel 需 200ms~2s，线上服务须提前签名编译并开启磁盘缓存：

```python
from numba import cuda

# ::1 声明 C-连续数组，省去通用 stride 乘法指令！cache=True 持久化到 __pycache__/*.nbc
@cuda.jit("void(float32[::1], float32[::1], int32)", cache=True, fastmath=True)
def fast_scale(x, out, n):
    i = cuda.grid(1)
    if i < n:
        out[i] = x[i] * 2.0
```

---

## 3. `__cuda_array_interface__`：跨框架零拷贝共享显存

PyTorch、CuPy、Numba、RAPIDS 通过 **v3 `__cuda_array_interface__`** 交换设备指针，杜绝 `GPU → CPU → GPU` 往返拷贝：

```python
import torch
from numba import cuda

t = torch.randn(1_000_000, device="cuda", dtype=torch.float32)
d_view = cuda.as_cuda_array(t)  # 零拷贝视图，指针生命周期仍归 t！
stream = cuda.external_stream(torch.cuda.current_stream().cuda_stream)
fast_scale[4096, 256, stream](d_view, d_view, t.numel())  # 务必对齐 PyTorch 当前流！
```

| 字段 | 类型与语义 | 生产易错点 |
|---|---|---|
| `data` | `(int_ptr, read_only)` 设备首地址 | 生命周期仍归原框架（PyTorch），**原 Tensor `t` 不可在 Kernel 运行期被 GC** |
| `shape` / `strides` | 维度元组 / 字节步长（`None` 表 C-连续） | 非连续切片（如转置）传入前先 `.contiguous()`，否则访存严重非合并 |
| `typestr` | NumPy 类型描述符（如 `'<f4'`） | 不支持 `bfloat16` 原生协议，BF16 Tensor 须视图转为 `uint16` 手动解包 |
| `stream` | v3 同步流语义（`1` 默认流 / 指针） | 务必用 `cuda.external_stream` 显式绑定，避免跨流数据竞争 |

---

## 4. 能力边界：Numba vs Triton vs CUDA C++ 选型矩阵

| 维度 | Numba CUDA | OpenAI Triton | 原生 CUDA C++ (CUTLASS) |
|---|---|---|---|
| 抽象层级 | 线程级 SIMT | **Block 级矩阵分块（自动合并/片内调度）** | 全层级（含 PTX 内联） |
| Tensor Core (`mma`/`wgmma`) | **不支持** | **原生自动生成（`tl.dot`）** | 完全可控 |
| 异步硬件特性 | 无 `cp.async` / TMA | 编译器自动软件流水线 | 完全手控 |
| 主机 Launch 开销 | **较高（50~150 $\mu$s）** | 低（配 C++ wrapper / `torch.compile`） | 极低（~3~5 $\mu$s） |
| 最佳定位 | 科研原型、数值模拟 | **AI 融合算子主力（FlashAttn / Norm）** | 极致库内核、图/稀疏、推理引擎 |

---

## 5. 工程坑与面试深挖 Q&A

- **高频工程坑**：① 直接传 NumPy 数组给 Kernel 会隐式触发同步 H2D + D2H 拷贝（必须预先 `to_device` 或 `as_cuda_array`）；② `cuda.shared.array(shape, dtype)` 静态大小须为编译期常量；③ 极短 Kernel（$<50\,\mu\text{s}$）在 Numba 中常被 Python 侧 Launch 调度耗时淹没。
- **Q1：Numba CUDA 与 CuPy `RawKernel` 核心区别？**
  A：Numba 将 Python 语法经 LLVM/NVVM 编译为 PTX；CuPy `RawKernel` 直接用 NVRTC 编译 CUDA C++ 源码字符串，支持模板、`float4`、内联 PTX 与 Tensor Core，上限等同原生 CUDA。
- **Q2：用 `as_cuda_array(torch_tensor)` 为何偶尔出现随机脏数据？**
  A：未通过 `cuda.external_stream(torch.cuda.current_stream().cuda_stream)` 对齐流，导致 Numba 在 PyTorch 写入完成前提前读取。
- **Q3：写融合 FlashAttention 或量化 GEMM 为何选 Triton 而不选 Numba？**
  A：此类算子依赖 Tensor Core MMA、`cp.async`/TMA 流水线与 Shared Memory Swizzle 消 Bank Conflict；Numba 停留在 SIMT 标量模型，无法调度这些硬件单元，算力不到 Triton/CUDA 的 1/10。

---

**关联学习**：[Day 21 PyTorch 扩展](../day21_pytorch_extension/README.md) · [Day 37 ctypes / Day 38 Cython](../day37_ctypes_cuda/README.md) · [Day 41 Triton 入门](../day41_triton_intro/README.md)
