# CUDA 进阶专题：Triton 接入 `torch.compile`、FakeTensor 推导与 CUDA Graph 规范

> 关联主线：[Day 46 实践说明](./README.md) · 前置关联：[Day 40 PyTorch 分发器与 TORCH_LIBRARY](../day40_pytorch_cuda_extension/CUDA-专题-PyTorch分发器ATen布局与CUDA扩展避坑.md) · [Day 45 Fused MLP](../day45_triton_fused_mlp/CUDA-进阶专题-Fused-MLP前反向融合不对称性解析.md) · 延伸实战：[Day 92 CUDA Graph](../day92_cuda_graph/README.md)

[README](./README.md) 已经用传统 `torch.autograd.Function` 串通了 Triton 前反向求导。然而在 PyTorch 2.4+ 以 **`torch.compile`（TorchDynamo + AOTAutograd + TorchInductor）** 为核心的现代训练与推理栈中，直接把 `@triton.jit` 塞进 `autograd.Function` 往往会引发隐蔽的 **Graph Break（图打断）**、无法参与上下游自动融合，甚至在开启 **CUDA Graph** 时直接崩溃。本文给出 PyTorch 2.x 工业级标准接入规范。

---

## 一、为什么传统 `autograd.Function` + Triton 会破坏 `torch.compile`？

理解原因必须看清 `torch.compile` 的三段流水线：

```
  Python 模型代码
        │
        ▼
  1. TorchDynamo（字节码捕获） ──► 遇到不认识的 Python 包装 / 裸 C 扩展 ──► ❌ Graph Break!
        │                           整张计算图被硬生生切碎成两段子图，退回慢速 Python Eager 调度！
        ▼
  2. AOTAutograd（联合前反向图）──► 用 FakeTensor（仅含 shape/dtype/device，0 显存）跑一遍前反向
        │                           若自定义算子没有 Fake/Meta 实现 ──► ❌ 追踪报错或被迫图打断！
        ▼
  3. TorchInductor（代码生成）  ──► 把上下游算子融合成 Triton 代码 + 自动套 CUDA Graph
                                    若你的算子是规范 custom_op / triton_op ──► ✅ 无缝内嵌完整图！
```

### 两种官方现代注册 API 对比：`custom_op` vs `triton_op`

| 特性维度 | `@torch.library.custom_op`（PyTorch 2.4+） | `@torch.library.triton_op`（PyTorch 2.5+ 专供 Triton） |
| :--- | :--- | :--- |
| 适用内核类型 | 任意底层实现（CUDA C++、Triton、NumPy） | **专为 `@triton.jit` 内核设计**（配合 `wrap_triton`） |
| 对 Inductor 的可见性 | **不透明黑盒节点**（阻止 Graph Break，但不跨边界融合） | **半透明白盒节点**（Inductor 可感知其 Triton 元数据与自动调优，支持动态形状与部分图级优化） |
| `register_fake` 是否必填 | **必填**（否则 `torch.compile` 报错） | 可选（若函数体仅有 `torch.empty` + `wrap_triton`，PyTorch **可自动推导出 Fake 行为**！） |
| `register_autograd` | 支持 | 支持 |
| `torch.export` / AOTInductor | 原生支持 | 原生支持 |

---

## 二、标准三步曲：`triton_op` / `custom_op` + `register_fake` + `register_autograd`

下面展示工业界推荐的完整无图打断接入模板（同时适用于 `custom_op` 与 `triton_op`，不依赖 `torch.autograd.Function`）：

```python
import torch
from torch.library import triton_op, wrap_triton

# 第 1 步：声明一等算子（命名空间::算子名），mutates_args=() 声明为纯函数无原地修改
@triton_op("myops::fused_gelu_fwd", mutates_args=())
def fused_gelu_fwd(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    # 关键：用 wrap_triton(...) 包裹内核启动，让 Dynamo 捕获网格与元数据而非直接执行！
    wrap_triton(gelu_fwd_kernel)[grid](x, out, n, BLOCK_SIZE=1024)
    return out

# 若使用 @torch.library.custom_op，则必须显式注册 FakeTensor（Meta）推导函数：
@fused_gelu_fwd.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    # 严禁访问 x.data_ptr() 或调用 .item()！只能基于 shape/dtype/device 构造空张量
    return torch.empty_like(x)

# 反向算子同样注册为一等算子（这样连 backward 也能被 torch.compile 完整捕获进计算图！）
@triton_op("myops::fused_gelu_bwd", mutates_args=())
def fused_gelu_bwd(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    grad_x = torch.empty_like(x)
    n = x.numel()
    if n > 0:
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        wrap_triton(gelu_bwd_kernel)[grid](grad_out, x, grad_x, n, BLOCK_SIZE=1024)
    return grad_x

# 第 2 步：解耦注册 Autograd（setup_context 保存前向输入，backward 调用反向一等算子）
def _setup_context(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)

def _backward(ctx, grad_out):
    (x,) = ctx.saved_tensors
    # 确保上游梯度连续，防止非连续 grad_out 直接进 Triton 按线性偏移读错！
    return fused_gelu_bwd(grad_out.contiguous(), x)

fused_gelu_fwd.register_autograd(_backward, setup_context=_setup_context)
```

### FakeTensor 编写的三个关键细则

1. **零真实计算原则**：`register_fake` 收到的是 `FakeTensor`（底层没有真实 GPU 显存），任何试图读取数值的操作（如 `x.max().item()`）都会立刻触发 `DataDependentOutputException`。
2. **动态数据依赖形状（如 `nonzero` / 稀疏过滤）**：如果输出维度取决于输入数值本身，必须向编译上下文申请**未绑定符号整数（Unbacked SymInt）**：
   ```python
   ctx = torch.library.get_ctx()
   u0 = ctx.new_dynamic_size()
   return x.new_empty((u0, x.shape[-1]))
   ```
3. **原地修改（In-place / Mutating Ops）**：若 Triton 内核原地修改某个输入（如 `KV Cache` 写入 `cache`），必须在装饰器中显式写明 `mutates_args={"cache"}`，否则 `Functionalize` 会错误假设该张量未被改动并引发严重的内存别名错乱！

---

## 三、自动化验收：`opcheck` 与 CUDA Graph 捕获铁律

手写完注册代码后，绝不要只跑一遍 `forward` 就以为万事大吉。PyTorch 2.4+ 提供了官方“体检仪”——**`torch.library.opcheck`**，能自动对你的算子执行全套编译器兼容性审计：

```python
x = torch.randn(4096, device="cuda", dtype=torch.float16, requires_grad=True)
# 一次性自动校验：Schema 合规性、FakeTensor 形状一致性、AOTAutograd 梯度、Functionalize、动态形状！
torch.library.opcheck(fused_gelu_fwd, (x,))

# 验证零 Graph Break（出现任何图打断直接抛异常失败！）
compiled_fn = torch.compile(fused_gelu_fwd, fullgraph=True, mode="reduce-overhead")
y = compiled_fn(x)
```

### 通过 `mode="reduce-overhead"`（CUDA Graph 捕获）的四条生死红线

在 LLM Decode 或高 QPS 推理中，开启 CUDA Graph（见 [Day 92](../day92_cuda_graph/README.md)）能把单步几十微秒的 Python/CUDA Launch 延迟压到近乎为零。你的 Triton 算子若想安全被 CUDA Graph 录屏重放，必须严格遵守：

| 红线项 | 违禁写法示例 | 为什么会炸毁 CUDA Graph | 合规替代方案 |
| :--- | :--- | :--- | :--- |
| **1. 禁止 Host-Device 同步** | `if (x > 0).any().item():` / `print(x)` | 录屏期间流尚未真正执行，CPU 同步等待直接报 `cudaErrorStreamCaptureUnsupported` | 把条件判断下沉到 Triton Kernel 内部用 `tl.where` 处理 |
| **2. 禁止冷启动 JIT/Autotune 落在录屏内** | 未 Warmup 直接进 `torch.cuda.graph(g)` | 首次编译或 Autotune 试跑会动态分配显存并跨流同步 | 在 Graph Capture 之前至少执行 **2~3 次完整 Warmup** |
| **3. 禁止动态改写张量指针来源** | 在 Wrapper 里把输入拷到新创建的临时 CPU 数组再算 | Replay 阶段张量地址固定，CPU 侧控制流不会再次执行！ | 全程仅操作输入与预先推导好的固定形状显存缓冲区 |
| **4. 必须遵循当前 CUDA Stream** | 手动硬编码独立 Stream 启动内核 | 脱离被 Capture 的 Stream 会导致依赖丢失或报错 | Triton 默认自动绑定 `torch.cuda.current_stream()`，切勿随意切流 |

---

## 四、高频面试追问

1. **`torch.compile(fullgraph=True)` 中 `fullgraph=True` 的工程意义是什么？自定义 Triton 算子为什么常在这里报错？**
   - 答：`fullgraph=True` 强制整段模型编译成单张无断裂的 FX 计算图，一旦遇到无法追踪的代码直接报错而非静默降级。传统写法把 `@triton.jit` 包在普通 Python 函数或裸 `autograd.Function` 里，且未注册 `FakeTensor` 推导规则，Dynamo/AOTAutograd 无法在不分配真实显存的情况下推演输出元数据，因而必然触发 Graph Break。
2. **`@torch.library.triton_op` 相比通用的 `@torch.library.custom_op` 有什么额外优势？**
   - 答：`custom_op` 对 Inductor 而言是一个完全不透明的黑盒节点，且必须手写 `register_fake`；而 `triton_op` 配合 `wrap_triton` 把 Triton 内核作为可识别的原生编译单元暴露给 Inductor，不仅能自动推导多数简单张量的 Fake 行为，还能更好地与 Inductor 的动态形状符号系统、Autotune 缓存和 CUDA Graph 调度协同。
3. **在 `register_autograd` 的 `_backward` 中，为什么往往要对 `grad_out` 调用 `.contiguous()`？**
   - 答：即使前向输入 `x` 是连续的，反向传播中上游算子传下来的 `grad_out` 也完全可能是非连续视图（例如经过 `expand` 广播、`transpose` 转置或切片拼接）。若 Triton 反向 Kernel 假设了 1D 连续内存分布，直接传非连续 `grad_out` 会导致静默算错梯度！
4. **为什么在 `torch.compile(mode="reduce-overhead")` 下，如果某个 Triton 算子带 `@triton.autotune` 却没做充分 Warmup，可能会在第一次跑 CUDA Graph 时失败？**
   - 答：`@triton.autotune` 在首次遇到某个 `key` 时需要把多个候选 Config 逐一编译、执行并用 `cudaEvent` 同步测速，这个过程包含显存分配、跨流同步与 JIT 编译，全部都是 CUDA Graph Capture 严格禁止的操作；只有先在非捕获模式下 Warmup 命中并锁定缓存中的最优 Config，后续 Capture 才会只录制那唯一一次干净的 Kernel Launch。
