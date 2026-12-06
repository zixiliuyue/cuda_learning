# CUDA 核心专题：PyTorch 分发器、ATen 张量内存布局与 CUDA 扩展避坑指南

> 关联主线：[Day 40 实践说明](./README.md) · 相关进阶：[Day 36 pybind11 与 DLPack](../day36_pybind11_cuda/CUDA-进阶专题-pybind11零拷贝DLPack与GIL释放工程.md) · [Day 46 Triton 接入 torch.compile 与 FakeTensor](../day46_triton_torch_integration/CUDA-进阶专题-Triton接入torch-compile与FakeTensor规范.md) · [Day 87 PyTorch 底层原理](../day87_pytorch_internals/README.md) · [Day 92 CUDA Graph](../day92_cuda_graph/README.md)

[README](./README.md) 已经完整走通了 `CUDAExtension + PYBIND11_MODULE + torch.autograd.Function` 的入门链路。然而在真实的大模型训练/推理基础设施中，**照搬入门写法会立刻踩爆四大生产地雷**：
1. 绕过 PyTorch Dispatcher，导致算子一进 `torch.compile` 就触发 Graph Break，无法参与融合与 AOTInductor；
2. 盲目调用 `.data_ptr<T>()` 忽略非连续（non-contiguous）步长与偏移，静默产出错误数值；
3. Kernel 启动漏传当前 Stream，破坏多流并行并导致 **CUDA Graph 捕获直接崩溃**；
4. 忽略 `CUDAGuard`，多卡推理/训练时跨卡 Launch 触发非法显存访问。

本文从 PyTorch 底层架构出发，系统拆解这四大核心机制，建立工业级 C++/CUDA 扩展的工程规范。

---

## 一、PyTorch Dispatcher（分发器）与 DispatchKey 架构

在 PyTorch 内部，一个算子（如 `aten::add` 或你自定义的 `myops::fused_rmsnorm`）并不是直接写死调用某个 CUDA 函数，而是经过 **Dispatcher 统一路由**。PyTorch 之所以能用同一套 Python API 无缝支持 CPU/CUDA/MPS/XPU、自动求导（Autograd）、混合精度（Autocast）、批处理向量化（`vmap`）、函数化（`Functionalize`）以及 `torch.compile` 符号追踪（`FakeTensor`/`Meta`），全靠 **DispatchKey 优先级栈**。

### 1.1 DispatchKeySet 位图与剥洋葱式调用栈

每个 `torch::Tensor` 的元数据里都维护着一组激活的 `DispatchKey`（如 `CUDA` + `AutogradCUDA`），同时线程局部状态（TLS）也维护着全局模式开关（如 `autocast`、`no_grad`、`torch.compile` 的 `ProxyTorchDispatchMode`）。当算子被调用时，Dispatcher 把“所有输入 Tensor 的 Key 集合 ∪ 线程局部模式 Key”合并为一个 64 位位图 **`DispatchKeySet`**，并按**严格优先级从高到低**依次路由：

```
Python 调用: torch.ops.myops.fused_ln(x, w, b, eps)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                 PyTorch Dispatcher                        │
│  计算 active_keyset = (Input Tensor Keys ∪ TLS Mode Keys) │
└──────────────────────────┬────────────────────────────────┘
                           │ 按优先级依次剥离最高位 Key（Redispatch）
                           ▼
  1. [Functionalize]  ──► 消除原地修改（in-place），供 torch.compile 安全变换
  2. [AutocastCUDA]   ──► AMP 上下文自动转换 FP16/BF16/FP32 精度
  3. [Batched / vmap] ──► 自动处理批次维映射
  4. [AutogradCUDA]   ──► 记录计算图节点（Node）、保存前向张量、准备反向钩子
  5. [Meta / Fake]    ──► 仅推导输出 shape/dtype/device，不分配真实显存！
  6. [CUDA (Backend)] ──► 最终落到你手写的 CUDA Kernel Launcher！
```

### 1.2 为什么旧式 `PYBIND11_MODULE` 是“二等公民”？

| 特性对比 | 旧式 `PYBIND11_MODULE` (`m.def`) | 现代 `TORCH_LIBRARY` / `torch.library` |
| :--- | :--- | :--- |
| 是否经过 Dispatcher | **否**（Python 直接硬调 C++ 函数） | **是**（注册为 `torch.ops.<ns>.<op>`） |
| `torch.compile(fullgraph=True)` | **必然触发 Graph Break**（黑盒函数） | **完全兼容**，支持无缝图内嵌与后端调度 |
| `FakeTensor` / `Meta` 推导 | 不支持 | 注册 `Meta` 实现即可零显存形状推导 |
| `autocast` / `vmap` / `Profiler` | 全部失效或需手写适配 | 自动接入 PyTorch Profiler 与全局模式栈 |
| C++ 侧调用（LibTorch / AOTInductor） | 无法脱离 Python 调用 | C++ 直接通过 `c10::Dispatcher` 无装箱（Unboxed）调用 |

> **关键认知**：Boxed（装箱，经 `IValue` 栈中转）与 Unboxed（无装箱，直接按 C++ 原生签名函数指针调用）是 Dispatcher 高性能的保障——常规 CUDA 算子走 Unboxed 路径，单次分发开销仅几十纳秒，完全无需为了所谓“省开销”而绕开 Dispatcher。

---

## 二、ATen 内存模型：`TensorImpl`、`Storage` 与 `sizes/strides/storage_offset`

很多人在写 CUDA 扩展时只知道 `x.data_ptr<float>()`，却在传入 `x.transpose(0, 1)`、`x[:, ::2]`、`x.expand(...)` 或 `channels_last` 张量后踩出灾难性静默 Bug。根本原因是没有理解 ATen 的**逻辑视图与物理存储分离设计**。

### 2.1 三层物理结构图

```
torch::Tensor (轻量值语义句柄，仅持有一个 intrusive_ptr)
      │
      ▼
c10::TensorImpl (逻辑视图元数据，每个 view 独立一份)
  ├── sizes_          : [4, 3]          # 逻辑形状
  ├── strides_        : [1, 4]          # 每个维度 +1 跨过的元素数（此处为转置视图！）
  ├── storage_offset_ : 12              # 相对底层显存首地址的元素偏移
  ├── dtype_          : Float32
  ├── key_set_        : {CUDA, AutogradCUDA}
  └── storage_ ───────┐
                      ▼
                c10::StorageImpl (物理显存块，多个 view 共享引用计数)
                  └── data_ptr_ ──► GPU HBM [ 0x7f10_0000 ... ] (由 CUDACachingAllocator 管理)
```

对于任意逻辑坐标 $(i_0, i_1, \dots, i_{d-1})$，其在底层物理显存中的精确元素位置为：

$$\text{phys\_idx} = \text{storage\_offset} + \sum_{k=0}^{d-1} i_k \cdot \text{stride}_k$$

### 2.2 四类高危非连续视图与 `.data_ptr<T>()` 陷阱

注意：`x.data_ptr<T>()` **已经自动加上了 `storage_offset_`**（即返回 `&storage[storage_offset]`），但它**绝不会替你重排非连续数据**！

| 常见 Python 操作 | `sizes` / `strides` 特征 | `is_contiguous()` | 直接按线性下标读 `data_ptr` 的后果 |
| :--- | :--- | :---: | :--- |
| `x.transpose(-1, -2)` | 末维步长 ≠ 1（如 `[1, N]`） | `False` | 读出完全错乱的转置前数据，无任何报错！ |
| `x[:, ::2]`（切片） | 某维步长 > 后续维度乘积 | `False` | 越界读入被切掉的中间元素！ |
| `x.expand(B, H, N)` | **广播维 `stride == 0`** | `False` | 读越界触发 `cudaErrorIllegalAddress`！ |
| `x.to(memory_format=torch.channels_last)` | NHWC 步长（C 维 stride=1） | `False`（按 NCHW 判） | 通道与空间像素完全错位！ |

### 2.3 工程决策：何时调用 `.contiguous()` vs 何时写 Stride-Aware Kernel？

1. **绝大多数自定义算子（推荐默认规范）**：在入口处显式防御，或者强制要求连续并在必要时拷贝：
   ```cpp
   // 策略 A（安全兜底）：自动转连续（若已连续则是 O(1) 零开销引用返回！）
   torch::Tensor x_c = x.contiguous();
   // 策略 B（严格高性能库，如 FlashAttention）：拒绝隐式拷贝，要求末维 stride == 1
   TORCH_CHECK(x.stride(-1) == 1, "输入张量最后一维必须连续（stride(-1) == 1）");
   ```
2. **需要零拷贝支持转置/切片（如 Attention 的 QKV 切片 `[B, S, H, D]`）**：不要强转 `.contiguous()` 浪费整块显存复制，而是在 Kernel 中把各维 `stride` 显式传入，或使用 ATen 提供的轻量视图封装 **`PackedTensorAccessor32`**（注意：若总元素数可能超过 `INT32_MAX` 即 21 亿，必须用 `PackedTensorAccessor64` 防止 32 位索引溢出）：
   ```cpp
   // 设备端安全跨步访问：自动按 stride 计算偏移，兼容任意 view
   template <typename scalar_t>
   __global__ void scale_2d_strided_kernel(
       torch::PackedTensorAccessor32<scalar_t, 2, torch::RestrictPtrTraits> x,
       torch::PackedTensorAccessor32<scalar_t, 2, torch::RestrictPtrTraits> y,
       float alpha) {
       int r = blockIdx.y * blockDim.y + threadIdx.y;
       int c = blockIdx.x * blockDim.x + threadIdx.x;
       if (r < x.size(0) && c < x.size(1)) {
           y[r][c] = static_cast<scalar_t>(static_cast<float>(x[r][c]) * alpha);
       }
   }
   ```

---

## 三、PyTorch 2.x 现代扩展规范：`TORCH_LIBRARY` 与 `torch.compile` 兼容

要让你的 C++/CUDA 算子在 PyTorch 2.x 中完美通过 `torch.compile(fullgraph=True)`、AOTAutograd 与 C++ 部署，必须彻底告别孤立的 `PYBIND11_MODULE`，改用 **`TORCH_LIBRARY` + `TORCH_LIBRARY_IMPL`** 三段式注册（Python 侧等价接口见 [Day 46 `torch.library.custom_op`](../day46_triton_torch_integration/CUDA-进阶专题-Triton接入torch-compile与FakeTensor规范.md)）。

### 3.1 完整 C++ 三段式注册模板

```cpp
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

// 1. 声明算子 Schema（定义统一签名、可变性与别名契约）
//    注意：若函数会原地修改某个参数，Schema 必须标注 Tensor(a!) 否则 torch.compile 会错误重排！
TORCH_LIBRARY(my_cuda_ops, m) {
    m.def("fused_silu_mul(Tensor gate, Tensor up) -> Tensor");
}

// 2. 注册 CUDA 后端实现
torch::Tensor fused_silu_mul_cuda(const torch::Tensor& gate, const torch::Tensor& up) {
    TORCH_CHECK(gate.is_cuda() && up.is_cuda(), "输入必须是 CUDA 张量");
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate 与 up 形状必须一致");
    TORCH_CHECK(gate.scalar_type() == up.scalar_type(), "dtype 必须一致");

    // 见第四节：多卡上下文守护 + 保证连续 + 获取当前 PyTorch CUDA 流
    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto g = gate.contiguous();
    auto u = up.contiguous();
    auto out = torch::empty_like(g);

    const int64_t numel = g.numel();
    if (numel == 0) return out;  // 空张量防御：防止 grid=(0) 启动报错！

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gate.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16,
        g.scalar_type(), "fused_silu_mul_cuda", [&] {
            const int threads = 256;
            const int blocks = (numel + threads - 1) / threads;
            fused_silu_mul_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                g.data_ptr<scalar_t>(), u.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), numel);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK(); // 立即捕获异步配置错误（替代手写 cudaGetLastError）
    return out;
}

TORCH_LIBRARY_IMPL(my_cuda_ops, CUDA, m) {
    m.impl("fused_silu_mul", &fused_silu_mul_cuda);
}

// 3. 注册 Meta/FakeTensor 推导（torch.compile 零显存符号追踪的通行证！）
torch::Tensor fused_silu_mul_meta(const torch::Tensor& gate, const torch::Tensor& up) {
    TORCH_CHECK(gate.sizes() == up.sizes());
    return torch::empty_like(gate); // Meta 设备上只构造元数据，耗时纳秒级、0 显存占用
}

TORCH_LIBRARY_IMPL(my_cuda_ops, Meta, m) {
    m.impl("fused_silu_mul", &fused_silu_mul_meta);
}
```

> **Schema 别名标注铁律**：在 `m.def` 中，纯函数返回新张量写作 `(Tensor x) -> Tensor`；如果算子会原地写回输出参数 `out`，必须写成 `(Tensor x, Tensor(a!) out) -> ()`，否则 `Functionalize` 与 Inductor 编译器会认为 `out` 未被修改，进而触发激进的死代码消除或内存复用冲突。

在 Python 端通过 `torch.ops.load_library("libmy_cuda_ops.so")` 加载后，即可直接调用 `torch.ops.my_cuda_ops.fused_silu_mul(gate, up)`，并通过 `torch.library.register_autograd` 绑定反向函数，全程零 `pybind11` 胶水代码！

---

## 四、CUDA 扩展生产避坑四件套

### 4.1 必须使用 `c10::cuda::getCurrentCUDAStream()`，严禁默认流 `0`

入门代码里常见 `kernel<<<blocks, threads>>>(...)`（省略第 4 个参数，隐式提交到 Legacy Default Stream `0`）。在真实 PyTorch 应用中这是**一级事故隐患**：
1. **破坏多流异步重叠**：PyTorch DDP/FSDP 和自定义 `with torch.cuda.stream(s):` 都工作在非默认流上；你的 Kernel 跑进流 `0` 会触发全设备隐式同步屏障，瞬间把计算-通信重叠打回串行；还可能与前驱算子产生竞态（读到未算完的显存）。
2. **直接撞毁 CUDA Graph**：CUDA Graph（见 [Day 92](../day92_cuda_graph/README.md)）严格禁止在 Capture 期间向默认流 `0` 提交任何操作，一运行就会直接抛出 `cudaErrorStreamCaptureUnsupported`。

### 4.2 多卡安全守卫：`c10::cuda::CUDAGuard`

假设当前进程默认设备是 `cuda:0`，但推理服务把张量 `x` 放在了 `cuda:1` 上并调用你的扩展：
- 如果没切设备上下文，你的 Kernel 会在 `cuda:0` 上启动并去读写 `cuda:1` 的显存指针 → **轻则静默走缓慢 P2P，重则直接 `cudaErrorIllegalAddress` 崩溃**！
- **标准解法**：在函数入口第一行放上 RAII 守卫：
  ```cpp
  const c10::cuda::CUDAGuard device_guard(x.device());
  ```
  它会自动调用 `cudaSetDevice(x.get_device())` 切到张量所在卡，并在函数返回（或抛异常）时自动恢复原先的设备索引，且对多输入应额外检查 `TORCH_CHECK(a.device() == b.device())`。

### 4.3 `AT_DISPATCH_*` 宏与半精度累加规范

大模型推理/训练大量使用 `FP16` (`at::Half`) 与 `BF16` (`at::BFloat16`)。使用 `AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, ...)` 可在一次模板展开中同时覆盖 `float/double/fp16/bf16`。注意在 Kernel 内部做归约、指数、除法时，应使用 `using acc_t = at::acc_type<scalar_t, /*is_cuda=*/true>;`（会自动把 `Half/BFloat16` 提升为 `float`，`float/double` 保持原精度），防止半精度溢出。

### 4.4 空张量、32 位索引溢出与编译期防踩坑检查表

| 隐藏雷区 | 触发条件 | 生产级防御写法 |
| :--- | :--- | :--- |
| **空张量（`numel() == 0`）** | 动态 batch / MoE 某专家分到 0 个 Token | 入口加 `if (numel == 0) return out;`，避免 `blocks=0` 引发非法启动 |
| **`int32` 索引溢出** | `numel > 2,147,483,647`（如 4K×4K×160 FP16 激活） | 线程全局索引与指针偏移一律使用 `int64_t`（或 `size_t`） |
| **输出显存分配浪费** | 用 `torch::zeros_like` 初始化即将全覆写的输出 | 改用 `torch::empty_like(x)`，省去一次全显存 `cudaMemsetAsync` 带宽！ |
| **Kernel 静默失败** | 忘记查启动错误，错账算到后面无关算子头上 | 紧跟 `C10_CUDA_KERNEL_LAUNCH_CHECK();` |
| **ABI 版本不匹配** | 编译扩展与运行 PyTorch 的 `_GLIBCXX_USE_CXX11_ABI` 不一致 | 始终通过 `torch.utils.cpp_extension.CUDAExtension` 获取宏，切勿手写裸 `nvcc` 拼参数 |

---

## 五、高频面试追问

1. **为什么 PyTorch 2.x 强烈建议用 `TORCH_LIBRARY` 替代传统 `PYBIND11_MODULE` 注册 CUDA 算子？**
   - 答：`PYBIND11_MODULE` 直接把函数暴露给 Python，完全绕开了 PyTorch Dispatcher。这样算子对 `torch.compile` 来说是不可追踪的黑盒（必触发 Graph Break），也无法自动接入 `Meta/FakeTensor` 推导、`Autocast`、`vmap` 与 AOTInductor C++ 导出。改用 `TORCH_LIBRARY` + `CUDA/Meta` 分离注册后，算子成为框架一等公民。
2. **如果一个 Tensor 是通过 `x.transpose(0, 1)` 得到的，直接调用 `x.data_ptr<float>()` 会发生什么？怎么优雅处理？**
   - 答：`transpose` 是 O(1) 视图操作，只交换了 `TensorImpl` 里的 `sizes_` 和 `strides_`，物理显存数据并未重排。此时直接按线性索引读写 `data_ptr` 会得到完全错误的转置前元素。工程上要么在入口调用 `x.contiguous()`（已连续时零拷贝，非连续时自动重排），要么把 `strides` 传进 Kernel（或用 `PackedTensorAccessor`）实现真正的 Stride-Aware 访存。
3. **在 CUDA 扩展中忘记传 `c10::cuda::getCurrentCUDAStream()` 会有哪两个严重后果？**
   - 答：第一，Kernel 会隐式提交到默认流 `0`，不仅破坏 `with torch.cuda.stream(s):` 的并发流顺序（可能与上游算子竞争读脏数据，并把计算通信重叠打回串行）；第二，在启用 **CUDA Graph Capture**（如 `torch.compile(mode="reduce-overhead")` 或 vLLM 解码图捕获）时会直接报错崩溃，因为 CUDA Graph 禁止捕获默认流操作。
4. **多 GPU 环境下为什么只检查 `x.is_cuda()` 不够，还必须加 `CUDAGuard`？**
   - 答：`is_cuda()` 只说明张量在某张 GPU 上，并不保证它就在当前线程的 `cudaSetDevice` 激活卡上。如果当前上下文是 GPU 0 而输入张量在 GPU 1，不加 `c10::cuda::CUDAGuard(x.device())` 就会把 Kernel 启动到 GPU 0 上去访问 GPU 1 的地址，触发跨卡错误或崩溃；RAII 守卫能确保切换设备并在函数退出/抛异常时自动还原。
5. **在 C++ 扩展里分配输出张量时，用 `torch::empty_like` 和 `torch::zeros_like` 有什么区别？什么场景下反而必须用 `zeros_like`？**
   - 答：`empty_like` 直接从 PyTorch `CUDACachingAllocator` 拿一块未清零的显存池块，几乎零耗时；`zeros_like` 会额外发射一个 `fill` Kernel 把整块显存写 0，白白浪费一次全局 HBM 写带宽。因此只要你的 Kernel 会覆写全部输出元素，就必须用 `empty_like`；只有当 Kernel 使用 `atomicAdd` 累加（如 Split-K 归约、Scatter-Add）或只写稀疏子集时，才必须用 `zeros_like`。
