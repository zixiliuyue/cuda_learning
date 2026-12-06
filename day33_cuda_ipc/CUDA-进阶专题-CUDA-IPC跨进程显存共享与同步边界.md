# CUDA 进阶专题：CUDA IPC 跨进程显存共享与同步边界

> 本专题是 [Day 33 README](./README.md) 的驱动底层、故障边界与分布式工程架构延伸。基础 3 步 `Get/Open/Close` 流程与句柄序列化概念请直接参阅主教程；下文深入剖析跨进程页表映射机制、**2MB 分配粒度与引用计数泄漏陷阱**、`cudaIpcEvent` 双层同步协议，以及新一代 **POSIX FD / Fabric Shareable Handle** 与 vLLM 多进程架构实践。
>
> **关联天数**：[Day 25 单机多卡拓扑与 P2P](../day25_multi_gpu/CUDA-进阶专题-单机多卡拓扑P2P与NUMA亲和性.md) · [Day 34 GPU 显存分配器内幕](../day34_memory_pool/CUDA-专题-CUDA显存分配器内幕与碎片治理.md) · [Day 39 NCCL AllReduce](../day39_nccl_allreduce/README.md)

---

## 1. 虚拟地址不同，物理页同一：驱动层的跨进程映射机理

在进程 A 中打印 `d_ptr_A = 0x7f1a_4000_0000`，通过 `cudaIpcOpenMemHandle` 在进程 B 中映射出来的指针可能是 `d_ptr_B = 0x7f88_c200_0000`——**二者数值毫不相同，却操作着同一块物理 HBM 内存**。

```text
进程 A (独立 GPU VA 空间)            NVIDIA 内核驱动 RM             进程 B (独立 GPU VA 空间)
d_ptr_A = 0x7f1a40000000            ┌──────────────────┐            d_ptr_B = 0x7f88c2000000
         │                          │  Allocation Obj  │                     │
         └───(GPU 页表 A)──────────►│  RefCount = 2    │◄───(GPU 页表 B)─────┘
                                    │  Phys HBM Pages  │
                                    └──────────────────┘
```

- **句柄内部究竟装了什么**：64 字节的 `cudaIpcMemHandle_t` 并非明文物理地址，而是由驱动签发的**不透明令牌（Opaque Token）**，包含物理内存对象 ID、导出设备 UUID、以及指针相对于底层物理分配基址的**字节偏移量**。
- **`cudaIpcMemLazyEnablePeerAccess` 标志的含义**：调用 `cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess)` 时，若进程 B 的当前设备与进程 A 导出显存所在的 GPU 不同（跨卡 IPC），该标志指示驱动**自动延迟建立两卡间的 P2P BAR1 映射**（免去消费进程手动 `cudaDeviceEnablePeerAccess`）；前提是两张卡的物理拓扑满足 `cudaDeviceCanAccessPeer == 1`！

---

## 2. 工业落地极易踩爆的三大工程边界

### 边界一：2MB 分配粒度、内存池切片与“幽灵显存泄漏”
这是 PyTorch 多进程与自研推理服务中最隐蔽的 OOM 根因：
1. **整块导出语义与偏移暴露**：`cudaMalloc` 在驱动底层通常按 **2 MB 物理大页粒度**分配。当你对一块内存池或大张量内部的某个子切片 `base + offset` 调用 `cudaIpcGetMemHandle` 时，驱动导出的是**整块底层物理 Allocation**（并在句柄内记下 `offset`）。这意味着消费进程理论上映射了整块 Allocation 的权限，存在越界安全隐患；更严重的是——
2. **引用计数锁死整块大内存**：底层 Allocation 维护全局引用计数（RefCount）。哪怕进程 A 已经对原指针调用了 `cudaFree`，只要进程 B **尚未调用 `cudaIpcCloseMemHandle`**（或 Python GC 尚未回收包装该共享张量的对象），这块物理显存就**永远不会归还给 GPU**！当你在 PyTorch CachingAllocator 的 20MB 大 Segment 上导出一个 4KB 小张量给子进程时，这 4KB 会把整个 20MB Segment 死死锁住无法回收！
3. **传统 IPC 不兼容 `cudaMallocAsync` 与 VMM**：旧版 `cudaIpcGetMemHandle` 仅支持经典 `cudaMalloc` 分配的显存，对 CUDA 11.2+ 异步内存池 (`cudaMallocAsync`) 和虚拟内存 (`cuMemCreate`) 指针会直接报错 `cudaErrorInvalidValue`！
   - **现代替代方案（Linux FD Shareable Handle / Fabric Handle）**：通过 Driver API `cuMemExportToShareableHandle(&fd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)` 导出一个标准的 Linux 文件描述符 `fd`，经 Unix Domain Socket 的 **`SCM_RIGHTS` 辅助消息**安全传递（带 OS 级进程权限隔离，不再怕句柄被猜中！），在消费进程用 `cuMemImportFromShareableHandle` 导入。在 NVLink Multi-Node（GB200 NVL72）集群中，更进一步演化为 `CU_MEM_HANDLE_TYPE_FABRIC` 跨节点共享句柄！

### 边界二：单进程自打开陷阱与进程异常崩溃（SIGKILL）
- **同进程自打开限制**：在同一个进程、同一个设备上，`cudaIpcOpenMemHandle` 打开自己导出的句柄在多数驱动版本下会直接返回 **`cudaErrorInvalidResourceHandle`**（CUDA 规范明确声明 IPC MemHandle 面向**不同进程**，同进程直接传指针即可）。
- **生产者崩溃风险**：若进程 A 意外被 `kill -9`（SIGKILL）强制杀掉，操作系统会关闭其驱动文件句柄并递减引用计数；虽然驱动保证了消费进程 B 仍持有引用期间物理页不立即覆写，但如果进程 B 依赖进程 A 的同步信号或元数据已损坏，极易陷入永久死锁或触发 GPU **MMU Page Fault（Xid 31）** 拖垮整机 Context。因此生产级跨进程共享必须配合心跳/文件锁或 `prctl(PR_SET_PDEATHSIG)` 联动回收。

### 边界三：`cudaIpcEvent` 跨进程 GPU 端同步的时序死穴
很多开发者以为“把 `cudaIpcEventHandle_t` 传给进程 B，进程 B 随时 `cudaStreamWaitEvent` 就能等进程 A 算完”——**大错特错！**

```text
进程 A (Producer)                                进程 B (Consumer)
  │                                                │
  ├─ 1. producer_kernel<<<..., streamA>>>(d_buf)   │
  ├─ 2. cudaEventRecord(ipcEvent, streamA)         │
  ├─ 3. [CPU 轻量信号: write(pipe) / atomic flag] ──┼─► 4. [CPU 收到信号后，保证 Record 已入队!]
  │     (绝不能省! 否则 B 若先执行 Wait 会直接穿透!)  │
  │                                                ├─ 5. cudaStreamWaitEvent(streamB, ipcEvent, 0)
  │                                                ├─ 6. consumer_kernel<<<..., streamB>>>(d_buf)
  │                                                │     (GPU 硬件自动等待 A 完成，零 CPU 阻塞!)
```

- **必须满足双层同步铁律**：GPU 端 `cudaStreamWaitEvent` 只等待**在它调用之前已经提交到驱动队列的 `cudaEventRecord`**。如果进程 B 在进程 A 执行 `cudaEventRecord` 之前就抢跑调用了 `cudaStreamWaitEvent`，由于 Event 尚未记录，Wait 会立刻返回成功，导致 `consumer_kernel` 读到半成品脏数据！
- **必须设置 `cudaEventInterprocess | cudaEventDisableTiming`**：跨进程事件严禁开启计时功能（硬件需要额外时间戳寄存器与跨上下文时钟对齐），漏掉 `cudaEventDisableTiming` 会直接返回 `cudaErrorInvalidValue`。

```cpp
// 正确的跨进程 Event 创建（省略任一 Flag 都会在 Export 时失败）
cudaEvent_t ev;
cudaEventCreateWithFlags(&ev, cudaEventInterprocess | cudaEventDisableTiming);
cudaIpcEventHandle_t ev_handle;
cudaIpcGetEventHandle(&ev_handle, ev);
```

---

## 3. 跨进程/多卡共享方案架构选型与工业案例

| 方案 | 作用范围 | 底层路径 | 典型延迟 | 工业级核心应用场景 |
| :--- | :--- | :--- | :---: | :--- |
| **POSIX Shared Memory (`shm_open`)** | 同机跨进程（CPU） | 主机 DDR 内存 | ~0.2 µs | CPU 预处理结果、控制面元数据、零拷贝 IPC 句柄交换通道 |
| **CUDA IPC (`cudaIpcMemHandle` / FD)** | 同机跨进程（同卡或 P2P 跨卡） | 物理显存直接页表映射 / NVLink | **~1–3 µs** | **PyTorch `mp.Queue` 传 CUDA Tensor**、**vLLM / TensorRT-LLM 多进程共享权重 & KV Cache**、Triton Inference Server 零拷贝推理 |
| **GPUDirect P2P (`cudaMemcpyPeer`)** | 同进程跨卡 | PCIe TLP / NVLink DMA | ~2–5 µs | 单进程多卡渲染、轻量自定义多卡调度 |
| **NCCL (SHM / P2P / IB RDMA)** | 单机与跨机多进程 | 单机自动底层用 CUDA IPC/P2P，跨机走 RDMA | ~5–20 µs | 分布式集合通信（AllReduce / AllGather / ReduceScatter） |
| **NVSHMEM** | 单机与 NVLink 域跨机 | GPU Kernel 发起单边 Put/Get（PGAS） | **< 2 µs** | MoE 细粒度 All-to-All（如 DeepEP）、超低延迟张量并行 |

### 工业实战揭秘：PyTorch `multiprocessing` 与 vLLM 如何驾驭 CUDA IPC？
- **PyTorch `ForkingPickler` 魔法**：当你用 `torch.multiprocessing.Queue` 把一个 CUDA Tensor 发给另一个进程时，PyTorch **绝不会把它拷贝到 CPU**！它在底层调用 `storage._share_cuda_()`，自动导出 `cudaIpcMemHandle_t`、底层 Allocation 偏移和 `cudaIpcEventHandle_t`，把几十字节的元数据打包发给目标进程，同时在发送端维护一个**引用计数保活队列**，直到接收端反馈“已打开并释放”才敢把该 Block 还给 `CUDACachingAllocator`！
- **vLLM Custom AllReduce**：在单机 8 卡 NVLink 环境下做小消息（几 KB ~ 几 MB）Tensor Parallel AllReduce 时，通用 NCCL 启动与协议开销占比偏高。vLLM 在初始化阶段用 **CUDA IPC 互相交换每张卡的对称暂存缓冲区指针**，推理时直接在一个定制 CUDA Kernel 内通过 P2P 指针一次性读写 8 张卡显存完成 One-Shot / Two-Shot AllReduce，将解码延迟压低 20%~40%！

---

## 4. 高频面试追问

1. **Q：为什么 CUDA IPC 在 Linux 上开箱即用，在 Windows（默认 WDDM 驱动模式）上却常常报 `cudaErrorNotSupported`？**
   - **A**：Windows 默认的 WDDM（Windows Display Driver Model）为了图形桌面稳定性，将 GPU 显存完全交由操作系统虚拟化调度器接管（支持显存分页换出到主机内存），物理显存地址并非固定常驻，导致跨进程物理页直接映射受阻；仅在切换到数据中心/专业卡专属的 **TCC（Tesla Compute Cluster）驱动模式** 或使用 Linux 原生内核驱动时，才完整支持无限制 CUDA IPC。
2. **Q：在容器（Docker / Kubernetes）环境中运行多进程 CUDA IPC（如 PyTorch DDP / vLLM）为什么经常卡死或报 `cudaErrorSystemNotReady` / `invalid resource handle`？**
   - **A**：CUDA IPC 的底层驱动映射依赖共享的 `/dev/shm` 与 **同一 PID Namespace** 校验（防止容器间越权访问物理显存）！在 Docker 中若两个容器未共享 `--ipc=host` 与 `--pid=host`（或在 K8s Pod 中未配置 `shareProcessNamespace: true` 及调大 `emptyDir` `/dev/shm`），驱动会直接拒绝跨容器 IPC 映射。
3. **Q：既然 CUDA IPC 可以跨进程共享显存，那多进程共享同一块 GPU 时，计算任务是如何调度的？会互相阻塞吗？**
   - **A**：默认情况下，不同进程拥有各自独立的 GPU Context，硬件按时间片抢占切换（Context Switch 耗时数十微秒），**无法同时把两个进程的 Kernel 填满同一时刻的空闲 SM**。若想让多个独立进程真正并发共享同一张 GPU 的 SM 算力，需在 Linux 宿主机开启 **NVIDIA MPS（Multi-Process Service）**，将多进程请求合并进同一个服务端 GPU Context 并发执行。
