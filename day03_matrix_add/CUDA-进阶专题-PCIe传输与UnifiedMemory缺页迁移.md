# CUDA 进阶专题：PCIe 传输链路与 Unified Memory 缺页迁移

> **本篇定位**：[Day 03 README](./README.md) 已经覆盖二维线程索引、行优先展平与显式/统一内存的基础 API 对比；本专题聚焦 CPU↔GPU 数据搬运的物理瓶颈——PCIe 带宽天花板、Pageable 与 Pinned 内存的真实 DMA 路径、Unified Memory 硬件缺页迁移机制，以及避免 CPU-GPU 乒乓抖动的工程策略。  
> **关联阅读**：[Day 03 README](./README.md) · [Day 05 理论性能算账](../day05_device_query/CUDA-进阶专题-GPU硬件参数与理论性能算账.md) · [Day 10 CUDA 流与拷贝引擎](../day10_streams/CUDA-专题-CUDA流隐式同步陷阱与硬件拷贝引擎.md) · [Day 34 内存池](../day34_memory_pool/README.md)

---

## 一、PCIe 传输带宽天花板：为什么它是头号瓶颈？

GPU 显存带宽（GDDR7 约 448 GB/s，HBM3 高达 3350 GB/s）与连接 CPU 的 PCIe 总线存在 **10× ~ 60× 的数量级鸿沟**。写算子前必须先算清 PCIe 的物理上限：

| PCIe 世代（x16 链路） | 单向理论速率 | 编码开销 | 单向实测上限 (H2D/D2H) | 双向并发上限（全双工） |
| :--- | :---: | :---: | :---: | :---: |
| **PCIe 3.0 x16** | 15.75 GB/s | 128b/130b | ~12 – 13 GB/s | ~24 – 25 GB/s |
| **PCIe 4.0 x16** | 31.51 GB/s | 128b/130b | ~25 – 27 GB/s | ~50 – 52 GB/s |
| **PCIe 5.0 x16** | 63.01 GB/s | 128b/130b | ~50 – 56 GB/s | ~100 – 110 GB/s |

> **为什么实测跑不到理论值？** 除了物理层 `128b/130b` 编码损耗外，PCIe 事务层包（TLP）还包含 12~16B 包头 + 4B LCRC 校验；在默认 `MaxPayloadSize = 256B` 时，协议载荷效率天然打折约 **88%~90%**。  
> **算账启示**：在 [Day 03 矩阵加法](./README.md) 这类极低算术强度算子中（读 A、B 写 C，每元素仅 1 FLOP），若数据原本在 CPU，PCIe 搬运耗时往往比 GPU Kernel 执行慢 **50 倍以上**——**绝对不要为单次轻量计算把数据跨 PCIe 搬上 GPU**，必须将整条计算图驻留在显存中。

---

## 二、Pageable vs Pinned 内存的底层 DMA 路径

操作系统用 `malloc` / `new` 分配的主机内存默认是**可分页内存（Pageable Memory）**，OS 随时可能将其物理页换出到磁盘或重新映射。GPU 的 DMA 拷贝引擎直接操作物理地址，**无法直接从可分页内存拉取数据**。

```text
【路径 A：Pageable 内存 (malloc)】 —— 双重拷贝 + CPU 参与 + 破坏异步
  Host Pageable RAM ──(1. CPU memcpy)──► Driver 内部临时 Pinned Buffer ──(2. PCIe DMA)──► GPU VRAM
                         ▲                                                   ▲
                 消耗主机内存带宽                                  cudaMemcpyAsync 退化为同步！

【路径 B：Pinned 页锁定内存 (cudaMallocHost)】 —— 零中转直接 DMA
  Host Pinned RAM ──────────────────────────(1. PCIe DMA 直达)──────────────────────────► GPU VRAM
```

| 维度 | Pageable (`malloc`) | Pinned (`cudaMallocHost` / `cudaHostRegister`) |
| :--- | :--- | :--- |
| **H2D 实测带宽 (PCIe 4.0)** | ~10 – 15 GB/s（受限于单核 CPU 拷贝与二次搬运） | **~25 – 27 GB/s**（打满 PCIe 有效上限） |
| **异步并发能力** | `cudaMemcpyAsync` 会阻塞主机直到中转拷贝完成 | 支持真正异步，与 Kernel 计算重叠（见 [Day 10](../day10_streams/CUDA-专题-CUDA流隐式同步陷阱与硬件拷贝引擎.md)） |
| **分配开销与隐患** | 极快（微秒级），OS 自由换页 | 分配极慢（毫秒级，需向 OS 锁页）；**过度锁页会饿死 OS 页缓存甚至触发系统卡顿/OOM** |

> **工程最佳实践**：永远不要在训练/推理循环内反复 `cudaMallocHost` / `cudaFreeHost`！应当在初始化阶段预分配固定大小的 **Pinned Memory Pool（或双缓冲 Ring Buffer）** 复用。

---

## 三、Unified Memory (UM) 硬件缺页迁移机制

从 Pascal（`sm_60`）架构开始，GPU 硬件内置了 **Page Fault Engine（缺页引擎）**，使得 `cudaMallocManaged` 得以实现按需迁移（On-Demand Page Migration）：

```text
  GPU Warp 访问未驻留虚拟地址 VA
         │
         ▼
  1. GPU MMU 触发缺页中断，暂停该 Warp（同 SM 其他 Warp 可继续执行）
         │
         ▼
  2. 通过 PCIe 向 Host 驱动发送 Page Fault 通知（按 4KB / 64KB / 2MB 页粒度聚合）
         │
         ▼
  3. Host 将对应物理页设为不可访问（更新 CPU 页表 + TLB Shootdown）
         │
         ▼
  4. DMA 经 PCIe 将页数据迁至 GPU 显存，更新 GPU 页表并恢复 Warp 执行
```

### 为什么直接用 `cudaMallocManaged` 往往很慢？

1. **缺页中断微秒级延迟**：单次硬件缺页往返耗时高达 **20 ~ 50 µs**，远高于显存延迟；如果 Kernel 访存分散，触发海量细粒度缺页，有效带宽甚至跌破 **1 GB/s**。
2. **页面乒乓抖动（Page Thrashing）**：若 CPU 与 GPU 交替读写同一块 4KB 内存页（哪怕访问的是页内不同字节！），硬件会不断在 PCIe 上来回驱逐该页。
3. **Windows WDDM vs Linux 差异**：在 Linux（支持 HMM / ATS 的新内核）上，UM 支持并发访问与更细粒度迁移；而在 **Windows WDDM 驱动**下，缺乏硬件并发页迁移支持，驱动会在 Kernel 启动时被迫将所有托管页整体迁移到 GPU，且 Kernel 运行期间 CPU 一旦触碰同一 Managed 指针可能直接触发段错误或全局同步。

---

## 四、驯服 Unified Memory：`cudaMemPrefetchAsync` 与 `cudaMemAdvise`

在需要处理超显存模型（Oversubscription）或简化内存管理时，**必须**配合预取（Prefetch）与访存提示（Advise）消除按需缺页的随机开销：

```cpp
// 1. 声明只读属性：允许 CPU 与多张 GPU 同时持有只读副本（Read-Duplication），彻底消除乒乓迁移
cudaMemAdvise(ptr, bytes, cudaMemAdviseSetReadMostly, deviceId);

// 2. 指定首选物理位置（数据优先驻留 GPU；若 CPU 偶尔读取，允许通过 PCIe 零拷贝映射直读而不迁回）
cudaMemAdvise(ptr, bytes, cudaMemAdviseSetPreferredLocation, deviceId);
cudaMemAdvise(ptr, bytes, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId);

// 3. 在 Kernel 启动前异步批量预取整块数据（走高速批量 DMA，消除运行时缺页中断！）
// 注：CUDA 13 起 cudaMemPrefetchAsync 参数支持 cudaMemLocation 结构体以统一表达 GPU/CPU 位置
cudaMemPrefetchAsync(ptr, bytes, deviceId, stream);
my_kernel<<<grid, block, 0, stream>>>(ptr, n);
// 计算完毕后提前异步预取回 CPU
cudaMemPrefetchAsync(ptr, bytes, cudaCpuDeviceId, stream);
```

| 提示策略 (`cudaMemAdvise`) | 底层行为 | 典型应用场景 |
| :--- | :--- | :--- |
| `SetReadMostly` | 在访问方本地建立只读副本（任一方写入则失效所有副本） | 只读权重表、共享查找表、多卡只读特征 |
| `SetPreferredLocation` | 锁定数据倾向驻留位置，阻止偶发访问触发整页迁移 | 显存热点参数、CPU 偶尔抽检的训练状态 |
| `SetAccessedBy` | 预先在目标设备页表中建立直接映射，避免首次访问缺页 | 跨 PCIe 稀疏读取大表（如推荐系统 Embedding） |

---

## 五、性能剖析与排查清单

使用 Nsight Systems（`nsys`）定位数据传输与 UM 瓶颈：

```bash
# 采集 CUDA API、显存拷贝与 Unified Memory 缺页事件
nsys profile --trace=cuda,osrt --cuda-um-cpu-page-faults=true --cuda-um-gpu-page-faults=true ./matrix_add
```

- **排查指标 1**：在 `cuda_gpu_mem_time_sum` 中检查 H2D 实测带宽，若在 PCIe 4.0 上显著低于 20 GB/s，立即检查是否误用了 `malloc`（Pageable）或单次传输包过小（< 1 MB）。
- **排查指标 2**：在时间轴上观察是否存在密集的 `GPU Page Fault` / `Page Migration` 条目；若存在，优先用 `cudaMemPrefetchAsync` 把碎片缺页合并为单次连续 DMA。
- **排查指标 3**：若目标平台为 Windows 且追求极致端到端吞吐，生产环境仍应优先选择 **Pinned Memory + 显式 `cudaMemcpyAsync` + 多流流水线**（见 [Day 10 专题](../day10_streams/CUDA-专题-CUDA流隐式同步陷阱与硬件拷贝引擎.md)）。
