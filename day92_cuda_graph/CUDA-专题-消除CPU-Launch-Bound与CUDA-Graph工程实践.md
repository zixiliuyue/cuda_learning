# CUDA 进阶专题：消除 CPU Launch Bound 与 CUDA Graph 工程实践

> 基础示例见 [Day 92 README](./README.md) · 推理引擎上下文见 [Day 57 vLLM / TRT-LLM](../day57_vllm_trtllm/README.md) · 剖析工具见 [Day 35 Nsight](../day35_nsight_profiling/README.md) · 配套算子见 [Day 94 PagedAttention](../day94_paged_attention_cuda/README.md)

在现代 LLM 推理引擎（vLLM、SGLang、TensorRT-LLM）中，**关闭 CUDA Graph 会让小 Batch 下的 Decode 生成速度直接腰斩**。本文从硬件微秒级时间账单出发，彻底讲透 **CPU Launch Bound 的物理本质、`cudaGraph` 生命周期与热更新、动态 Shape 分桶（Bucketing）与 PagedAttention 协同设计，以及 Graph Memory Pool 显存权衡**。

---

## 一、为什么 LLM Decode 会撞上 CPU Launch Bound？

以 7B/8B 模型（32 层）在 H100 / RTX 4090 上执行 `Batch=1~4` 的 **Decode 阶段**为例：
- 每层含 10–15 个独立算子（RMSNorm、QKV Linear、RoPE、KV Append、PagedAttn、O-Proj、MLP、AllReduce…），**单 Token 需发射 350–500 个微秒级 CUDA Kernel**；
- 小 Batch 下每个 Kernel 在 GPU 上仅执行 **2–8 µs**；但 CPU 侧经 Python 解释器 → C10 Dispatcher → `cudaLaunchKernel` → 驱动压队列，**单次发射开销高达 8–18 µs**！

```text
【Eager 模式 Decode（CPU Launch Bound：GPU 超 50% 时间在等 CPU 发令！）】
CPU Thread : [Py+C10+Launch K1:12µs][Launch K2:12µs][Launch K3:12µs][Launch K4:12µs]
GPU Stream :             [K1:4µs]······[K2:5µs]·····[K3:3µs]·······[K4:6µs]
                                 ▲ 8µs空泡      ▲ 7µs空泡      ▲ 9µs空泡

【CUDA Graph 模式（1 次 Launch 发射 400 节点 DAG！）】
CPU Thread : [cudaGraphLaunch: ~3µs] ─────────────── (CPU 空闲，可并行处理采样与调度)
GPU Stream :    [K1][K2][K3]...[K400]  ◀── 硬件 Command Processor 连续派发，间隙 < 0.5µs
```

| 阶段 | 单 Kernel GPU 耗时 | CPU 发射耗时 | 主导瓶颈 | 开启 CUDA Graph 收益 |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill（长 Prompt）** | 200 µs – 5,000 µs | ~12 µs | **GPU Compute-Bound** | 微乎其微（< 2%），且变长难分桶 |
| **Decode（中小 Batch）** | **2 µs – 15 µs** | ~12 µs | **CPU Launch-Bound** | **极大（TPOT 降 30%–60%）** |

> **`nsys` 一眼诊断**：时间轴上 CPU API 行密密麻麻无缝排满 `cudaLaunchKernel`、下方 GPU 行呈“细碎针刺 + 大片空白间隙”，即典型 CPU Launch Bound。

---

## 二、CUDA Graph 全生命周期与热更新机理

CUDA Graph 将**图定义（Define）**与**图执行（Execute）**分离，核心四阶段如下：

```text
1. Stream Capture        2. Instantiate               3. Replay (高频热路径)   4. Update
cudaStreamBeginCapture ──▶ cudaGraphInstantiate ──▶ cudaGraphLaunch (×N次) ──▶ cudaGraphExecUpdate
   录下 Kernel/Memcpy/      校验 DAG 拓扑并预编译      单次敲门铃(~3µs)提交      热更新参数/指针，
   Event/ChildGraph DAG     GPU 设备端 Command Buffer  整张图无空泡连续执行      免销毁重建开销
```

1. **三种 Capture Mode（多线程服务避坑）**：
   - `cudaStreamCaptureModeGlobal`（默认）：捕获期间**整个进程任意线程**的不安全 CUDA 调用都会报错，多线程推理服务极易误杀；
   - **`cudaStreamCaptureModeThreadLocal`（生产标配）**：仅约束当前捕获线程，放行其他后台请求线程。
2. **热更新与条件节点**：标量参数或缓冲指针微调时，调用 **`cudaGraphExecKernelNodeSetParams` / `cudaGraphExecUpdate`** 微秒级更新；CUDA 12.4+ 更提供 **Conditional Graph Nodes（`IF`/`WHILE`）**，支持由 GPU 侧条件变量控制图内分支（如单图完成多步投机解码）。

---

## 三、严格捕获约束与静态缓冲区模式实战

实例化会将所有 Kernel 的 Grid/Block 维度与张量**虚拟显存地址**永久固化进 GPU 命令缓冲，由此导出 4 条工程铁律：

1. **静态缓冲区模式（Copy-In → Replay → Read-Out）**：预分配固定地址的静态输入/输出张量；每次推理前异步 D2D `copy_()` 填新数据，再 `graph.replay()`，最后读静态输出。
2. **严禁隐式 Host 同步**：`if tensor.sum() > 0:`、`tensor.item()`、`.cpu()`、`torch.nonzero()`（动态输出 Shape）会立即抛 `cudaErrorStreamCaptureUnsupported`。
3. **非默认流（Side Stream）+ 预热（Warmup）**：PyTorch 禁止在 Default Stream 捕获；捕获前必须在同一侧流跑 **2–3 次 Warmup**，确保 cuBLAS Workspace 与 `CUDACachingAllocator` 稳定（杜绝捕获期内触发 `cudaMalloc`）。
4. **GPU 侧 RNG 状态**：采样或 Dropout 的 `PhiloxCudaState` 偏移必须存于 GPU 张量并在图内递增，不可固化 CPU `int` 种子。

```python
import torch

# 1. 预分配固定地址的静态 I/O 与 PagedAttention 元数据张量
static_ids   = torch.zeros(MAX_B, dtype=torch.long, device="cuda")
static_pos   = torch.zeros(MAX_B, dtype=torch.long, device="cuda")
static_slots = torch.zeros(MAX_B, dtype=torch.long, device="cuda")
static_out   = torch.empty((MAX_B, VOCAB), dtype=torch.bfloat16, device="cuda")

# 2. 非默认流 Warmup（完成 cuBLAS/Allocator 懒初始化）
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model(static_ids, static_pos, static_slots)
torch.cuda.current_stream().wait_stream(s)

# 3. 绑定共享内存池捕获整图
g = torch.cuda.CUDAGraph()
shared_pool = torch.cuda.graph_pool_handle()  # 多分桶共享激活内存池的关键句柄！
with torch.cuda.graph(g, pool=shared_pool, stream=s):
    static_out.copy_(model(static_ids, static_pos, static_slots))

# 4. 线上重放热路径
def decode_step(ids, pos, slots):
    b = ids.size(0)
    static_ids[:b].copy_(ids); static_pos[:b].copy_(pos); static_slots[:b].copy_(slots)
    g.replay()
    return static_out[:b]
```

---

## 四、生产引擎魔法：动态 Shape 分桶（Bucketing）与 PagedAttention

### 4.1 Batch Size 分桶 + Dummy Padding
vLLM / SGLang 启动时预捕获阶梯分桶图：`[1, 2, 4, 8, 16, 24, 32, ..., 256, 512]`：
- 实际并发 $B=11$ 时向上命中 **`bucket=16`**，后 5 个槽位填 Dummy Padding（`slot_mapping = -1` 跳过 KV 写回）；
- 小 Batch 下权重加载占主导，多算 5 个 Dummy Token 几乎零耗时增长，却完整拿满消除 Launch Bound 的红利；当 $B > 512$ 转为 Compute-Bound 时自动退回 Eager。

### 4.2 为何变长 `seq_len` 能装进静态 CUDA Graph？
关键在于 **PagedAttention / FlashInfer 的间接寻址**：Kernel 的 `gridDim` 只取决于 `bucket_batch_size` 与固定分片上限，与每条请求的实际长度无关；不断变化的 `context_lens` 和 `block_tables` 存放在**固定地址的静态 GPU 元数据张量**中，每次 `replay()` 前通过异步 `copy_` 更新数值，图拓扑丝毫不变！

### 4.3 Piecewise CUDA Graph（vLLM V1 标配）
当开启 **Chunked Prefill**（同批混跑变长 Prefill + Decode）或动态 MoE 时，借助 `torch.compile` 在 Attention 处将图切段：把全部 **Linear / Norm / MLP / AllReduce** 封入分段 CUDA Graph，仅留动态 Attention 在图外 Eager 执行，消除 85%+ CPU Launch 开销。

---

## 五、Graph Memory Pool 显存膨胀陷阱与权衡

每张 CUDA Graph 默认锁定独立私有内存池以防中间激活区被外部覆盖。若 35 个分桶各自建池、每池锁 400 MB，将瞬间吞掉 **14 GB 宝贵 KV Cache 显存**！

```text
【工业级铁律：全局共享一个 shared_pool + 按 Batch 从大到小逆序捕获！】
Capture B=512 ──▶ 向 shared_pool 申请最大连续峰值激活区 (如 600 MB)
Capture B=256 .. B=1 ──▶ 100% 复用同一内存池 (新增中间激活显存 = 0 MB! 各图串行重放无冲突)
```

即便共享激活池，每张 `cudaGraphExec_t` 仍占约 10–30 MB 驱动命令缓冲（35 桶约 0.5–1.5 GB）。**显存/延迟权衡**：超长上下文缺 KV 显存时可调小 `--max-cudagraph-capture-size`（如 256）或稀疏化分桶；追求极限 TPOT 则加密小 Batch 分桶（`1,2,4,6,8...`）。

---

## 六、高频面试深挖题

1. **问：多卡 Tensor Parallel 包含 `NCCL AllReduce`，能直接捕获进 CUDA Graph 吗？**
   **答**：可以（NCCL 2.9+ 原生支持），前提是：① 捕获前须全员完成通信子初始化与至少 1 次 Warmup AllReduce；② **所有 TP Rank 必须以完全一致的顺序捕获相同分桶**，线上每步严格同步进入同一桶，防止不同 Rank 错位导致通信长度不匹配死锁。
2. **问：共享 `graph_pool_handle` 时，为什么必须按 Batch 从大到小逆序捕获？反过来会怎样？**
   **答**：从小到大捕获会先在内存池里切出零散小块，大桶申请连续大块临时激活时无法复用碎片，被迫额外向 GPU 申请新显存块导致峰值翻倍；从大到小逆序捕获则一次性分配紧凑最大块，后续小桶直接切片零碎片复用。
3. **问：开启 CUDA Graph 后 `nsys` 显示 `cudaGraphLaunch` 仅 3µs，但紧接着 `cudaStreamSynchronize` 仍很长，说明什么？**
   **答**：说明成功把瓶颈从 **CPU Launch Bound 推回了真正的 GPU Execution Bound**（CPU 瞬间交卷，老实等 GPU 搬完权重算完 Attention）。下一步优化应转向 **W4A16/FP8 权重量化、FlashDecoding Split-K 或投机解码**。
