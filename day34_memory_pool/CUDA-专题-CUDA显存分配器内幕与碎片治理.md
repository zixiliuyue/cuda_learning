# CUDA 核心专题：CUDA 显存分配器内幕与碎片治理

> 本专题是 [Day 34 README](./README.md) 的系统级底层深挖。基础 Bump Allocator 结构与对比实验请直接参阅主教程；下文直击 **`cudaMalloc`/`cudaFree` 隐式同步真相**、CUDA 11.2+ **Stream-Ordered Memory Allocator (`cudaMallocAsync`)** 调优、**PyTorch `CUDACachingAllocator` 源码级机理与碎片根因**，以及彻底终结外部碎片的 **CUDA Virtual Memory Management (VMM)**。
>
> **关联天数**：[Day 29 静态图显存规划](../day29_inference_engine/CUDA-进阶专题-静态计算图推理引擎显存复用与调度.md) · [Day 33 CUDA IPC 共享边界](../day33_cuda_ipc/CUDA-进阶专题-CUDA-IPC跨进程显存共享与同步边界.md) · [Day 50 PagedAttention](../day50_paged_attention/README.md) · [Day 87 PyTorch 底层机制](../day87_pytorch_internals/README.md)

---

## 1. 为什么 `cudaMalloc` / `cudaFree` 是异步流水线的“头号杀手”？

很多初学者只知道 `cudaMalloc` 慢（单次耗时常达 50~500 µs），却忽略了生产系统中更致命的隐形杀手——**`cudaFree` 触发的隐式全局设备同步（Implicit Device Synchronization）**！

### 深入硬件与驱动栈的真实成本
1. **OS 内核态切换与 MMU 页表刷新**：`cudaMalloc` 必须通过 `ioctl` 陷入 NVIDIA 内核驱动（Resource Manager），在全局空闲页表中寻找连续物理大页、更新 GPU MMU 页表、并在全卡所有 SM 广播 **TLB Shootdown（冲刷快表）**。
2. **为什么 `cudaFree` 必须强制等待全卡所有 Stream 清空？**
   - 传统 `cudaFree(ptr)` 函数签名里**没有 `cudaStream_t` 参数**！驱动无法得知用户是不是刚在 Stream 2 里发射了一个异步 Kernel 正在读写 `ptr`——如果此时直接把物理页回收再分给别人，就会造成毁灭性的内存踩踏。
   - 因此 CUDA 规范规定：`cudaFree` 在释放底层物理映射前，**必须隐式阻塞并等待该设备上所有 Stream 挂起的工作全部执行完毕**！

```text
[未池化：每次迭代中间夹杂一次 cudaFree 制造的灾难性 GPU 气泡]
Stream 0: ████ Kernel A ████              [气泡! 空转]              ████ Kernel C ████
Stream 1:       ████ Kernel B (长尾) ████─┐                         ▲
CPU Thread: ─Launch A─Launch B─[cudaFree(ptr) 强制等完 B!]──Launch C─┘
                                ▲ 整个流水线瞬间被一刀切断！
```

---

## 2. CUDA 原生解法：Stream-Ordered Memory Allocator（CUDA 11.2+）

从 CUDA 11.2 起，NVIDIA 在驱动层原生内置了工业级**流有序异步内存池**：`cudaMallocAsync` / `cudaFreeAsync` 与 `cudaMemPool_t`。

### 2.1 核心革命：把显存生命周期编排进 Stream 依赖图
- **零 CPU 同步的同流复用**：在 `stream` 中依次提交 `Kernel1(p1)` → `cudaFreeAsync(p1, stream)` → `cudaMallocAsync(&p2, sz, stream)` → `Kernel2(p2)` 时，驱动明白 `Kernel2` 必然在 `Kernel1` 之后执行，因此**无需等待 `Kernel1` 跑完、无需任何 CPU 阻塞，直接在虚拟时间线上瞬间把 `p1` 的物理地址复用给 `p2`**！
- **跨流安全复用**：当 Stream A 异步释放的块想被 Stream B 复用时，内存池自动检查二者之间是否已建立 `cudaEvent` 依赖（`cudaMemPoolReuseFollowEventDependencies`），或当 Stream A 实际执行过释放点后由驱动安全重用（`AllowOpportunistic`），彻底消除隐式全卡同步。

### 2.2 生产必调参数：为什么默认阈值会让你“白用异步池”？
默认创建的 `cudaMemPool_t` 有一个极其坑人的默认值：**`cudaMemPoolAttrReleaseThreshold = 0`**！
- **后果**：只要某条 Stream 上暂时没有挂起任务（同步点），驱动就会认为“池子闲着也是闲着”，立刻把池中所有空闲显存**全部退回操作系统**；下一轮迭代一启动，又被迫重走昂贵的内核态页表分配！
- **正确配置范式**：

```cpp
// 生产级 CUDA Stream-Ordered 内存池初始化（消除周期性回退驱动开销）
cudaMemPool_t mempool;
cudaDeviceGetDefaultMemPool(&mempool, /*device=*/0);

// 1. 将自动回收阈值拉满（或设为显存安全水位，如 8GB），防止迭代间隙把显存还给 OS
uint64_t threshold = UINT64_MAX;
cudaMemPoolSetAttribute(mempool, cudaMemPoolAttrReleaseThreshold, &threshold);

// 2. 在业务流上极速异步分配与释放（零隐式全卡同步）
float* d_tmp = nullptr;
cudaMallocAsync(&d_tmp, bytes, stream);
my_kernel<<<grid, block, 0, stream>>>(d_tmp);
cudaFreeAsync(d_tmp, stream);

// 3. 仅在长时空闲或跨框架（如交接给 TensorRT/NCCL）前，手动修剪释放多余缓存
cudaMemPoolTrimTo(mempool, /*minBytesToKeep=*/0);
```

---

## 3. PyTorch `CUDACachingAllocator` 源码级解剖

作为目前部署最广的深度学习显存分配器，PyTorch 的 `CUDACachingAllocator`（底层在 `c10/cuda/CUDACachingAllocator.cpp`）是一套高度精密的 **Slab + Best-Fit Free-List + 延迟流回收** 架构：

```text
                          PyTorch CUDACachingAllocator 内部层级
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │ 申请 size <= 1 MB ──► Small Pool (向 cudaMalloc 申请 2 MB Segment，512B 对齐)  │
 │ 申请 size >  1 MB ──► Large Pool (向 cudaMalloc 申请 20 MB 或按需超大 Segment) │
 └──────────────────────────────────────┬────────────────────────────────────────┘
                                        ▼
        Segment (物理连续显存段，由双向链表 Block* 切片组成):
        ┌──────────────┬───────────────────────┬──────────────┬─────────────────┐
        │ Block A      │ Block B (FREE)        │ Block C      │ Block D (FREE)  │
        │ (Allocated)  │ [挂入 std::set 索引]   │ (Allocated)  │ [可相邻合并]     │
        └──────────────┴───────────────────────┴──────────────┴─────────────────┘
```

### 3.1 四大核心机制
1. **Small / Large 双池隔离**：将小张量（Bias、标量、元数据 $\le 1\text{ MB}$）与大张量（激活、权重 $> 1\text{ MB}$）物理隔离在不同的 Segment 池中，防止海量微小持久张量像“钉子户”一样钉死在 20MB 大段中间，导致大段永远无法合并。
2. **Best-Fit 查找与 Block Splitting（分割）**：空闲块按 `(stream, size, ptr)` 存入红黑树 `std::set<Block*>`。收到请求时用 `lower_bound` 在 $O(\log N)$ 内找到**刚好能装下的最小空闲块**；若剩余空间足够大，切出前半部分返回，后半部分重新插回空闲树。
3. **归还合并（Coalescing）与同流复用**：调用 `free` 时，若该张量只被当前所属 Stream 使用过，立刻放回该 Stream 的空闲树，并检查双向链表中物理相邻的前驱/后继 Block 是否也空闲，若是则**无缝合并成更大的连续块**。
4. **跨流延迟回收（`tensor.record_stream(s)` 的隐蔽显存膨胀坑！）**：
   - 当你在数据加载流 `s_load` 分配张量，又丢给计算流 `s_comp` 使用时，必须调用 `record_stream(s_comp)` 防止主线程释放后立刻被 `s_load` 下次复用覆写。
   - **隐蔽副作用**：一旦挂了 `record_stream`，该 Block 释放时不会立刻回收，而是插入一个 `CUDA Event` 等待 `s_comp` 完成，由分配器在**后续某次 `malloc` 时顺手轮询 `cudaEventQuery`** 才释放！如果 CPU 发射跑得比 GPU 快很多，大量本可复用的中间激活会堆积在延迟队列里，导致显存凭空暴涨 20%~50%（工程上可用显式 `s_load.wait_stream(s_comp)` + 同步池或限定预取深度来根治）。

---

## 4. 外部碎片 OOM 的数学根因与 `PYTORCH_CUDA_ALLOC_CONF` 治理

### 4.1 经典“假 OOM”案发现场
报错信息：
> `CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 24.00 GiB of which 1.20 GiB is free. Of the allocated memory 14.50 GiB is allocated by PyTorch, and 7.80 GiB is reserved by PyTorch but unallocated.`

**为什么明明有 `7.80 GiB` 已保留却未使用的空闲显存（Reserved but Unallocated），连 `2.00 GiB` 都分不出来？**
答案是**外部碎片（External Fragmentation）**：这 7.80 GiB 被几十个零星存活的小张量（例如 KV Cache、梯度检查点、长寿命临时变量）切成了十几个彼此不相邻的 500 MB~1.5 GB 碎洞，没有任何一个**物理连续空洞** $\ge 2.00\text{ GiB}$！

```text
[外部碎片示意图：空闲总和 4.5GB，但申请 2.0GB 依然 OOM！]
| 已用 | 空 1.2GB | 钉子户 4MB | 空 1.5GB | 钉子户 2MB | 空 1.8GB |
        ▲ 彼此被极小的长寿命张量隔开，物理上无法合并成 2.0GB 连续块！
```

### 4.2 传统调优杠杆（治标但立竿见影）
通过环境变量 `PYTORCH_CUDA_ALLOC_CONF` 调整分配器行为：
- **`max_split_size_mb:128`（或 `256`）**：禁止分配器把大于该阈值（如 128 MB）的大空闲块切碎去满足小张量请求，强制大块留给大张量，大幅降低大块被“钉子户”污染的概率（代价是可能略微增加总 Reserved 显存）。
- **`garbage_collection_threshold:0.8`**：当 PyTorch 占用的显存比例超过 80% 时，主动触发内部空闲块整理与释放（无需等到真正 OOM 才做全量 `empty_cache()` 导致剧烈卡顿）。
- **`roundup_power2_divisions`**：将大张量尺寸适度向上取整到特定 2 的幂次分档，使不同步长（变长序列 LLM）释放的空闲块更容易被后续请求精准复用，避免反复切出无法使用的微小边角料。

---

## 5. 终极核武器：CUDA VMM（虚拟内存管理）彻底消灭外部碎片

传统 `cudaMalloc` 最大的架构枷锁在于：**它强绑定了“虚拟地址连续”与“物理显存连续”**。只要硬件上物理页被“钉子户”隔开，就永远拼不出连续大块。

CUDA 10.2 引入的低阶 Driver API **VMM（Virtual Memory Management）** 彻底解耦了二者——这也是 **PyTorch `expandable_segments:True`** 与 **vLLM PagedAttention** 背后的底层黑科技！

```text
                   CUDA VMM：物理离散页 ──► 虚拟连续大张量（零外部碎片！）
  连续虚拟地址空间 (cuMemAddressReserve 预留，不占物理显存)
  ┌──────────────────┬──────────────────┬──────────────────┬──────────────────┐
  │ VA [0..2MB)      │ VA [2..4MB)      │ VA [4..6MB)      │ VA [6..8MB)      │
  └────────┬─────────┴────────┬─────────┴────────┬─────────┴────────┬─────────┘
           │ cuMemMap         │ cuMemMap         │ cuMemMap         │ cuMemMap
           ▼                  ▼                  ▼                  ▼
  ┌──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┐
  │ 物理页 #1 │ [钉子户]  │ 物理页 #3 │ [其他块]  │ 物理页 #7 │ 物理页 #2 │ [空闲]    │
  └──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘
  HBM 物理显存（完全可以支离破碎！）
```

### VMM 四步核心原语（最小代码骨架）
```cpp
// 1. 查询物理分配最小粒度（现代 GPU 通常为 2 MB）
size_t gran = 0;
CUmemAllocationProp prop = {};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location = { CU_MEM_LOCATION_TYPE_DEVICE, device_id };
cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);

// 2. 预留超大连续虚拟地址区间（仅占页表地址空间，0 字节真实显存消耗！）
CUdeviceptr va_base = 0;
cuMemAddressReserve(&va_base, max_virtual_bytes, /*alignment=*/gran, 0, 0);

// 3. 按需动态申请分散的 2MB 物理内存句柄，并映射到连续虚拟地址槽位
CUmemGenericAllocationHandle phys_handle;
cuMemCreate(&phys_handle, gran, &prop, 0);
cuMemMap(va_base + offset, gran, 0, phys_handle, 0);

// 4. 开启当前 GPU 的读写访问权限（不设 Access 会触发非法地址 Fault）
CUmemAccessDesc access = {};
access.location = prop.location;
access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
cuMemSetAccess(va_base + offset, gran, &access, 1);
```

### PyTorch `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 的魔力
开启 `expandable_segments:True` 后，PyTorch 的每个 Segment 不再调用 `cudaMalloc` 固定死物理大小，而是通过 `cuMemAddressReserve` 预留海量连续虚拟地址，随着张量增长按 2MB 步进动态 `cuMemCreate` + `cuMemMap` **原地无拷贝无缝扩容**；当某块物理页空闲时，只需 `cuMemUnmap` 即可将这片零散物理页立刻重新 `cuMemMap` 到另一个需要大连续显存的虚拟段末尾！**原本 7.8 GB 碎片直接变成 7.8 GB 连续可用大显存，变长序列 LLM 训练/推理的外部碎片 OOM 几乎彻底绝迹！**

---

## 6. 显存诊断工具链与高频面试追问

| 诊断手段 | 适用定位问题 | 核心关注信号 |
| :--- | :--- | :--- |
| **`torch.cuda.memory_summary()`** | 区分真实 OOM vs 碎片 OOM | 对比 `Allocated memory` 与 `Reserved memory` 差值，以及 `num_alloc_retries`（>0 说明已触发过紧急 `empty_cache` 卡顿！） |
| **PyTorch Memory Snapshot** (`_record_memory_history` → Memory Viz) | 定位精确哪一行 Python 代码留了“钉子户”导致碎片或显存峰值尖刺 | 火焰图 + Time×Address 活性视图，一眼看穿哪个张量跨越了多个迭代未释放 |
| **`nsys profile --trace=cuda`** | 定位 `cudaMalloc`/`cudaFree` 隐式同步气泡 | CUDA API 轨道上出现超长 `cudaFree` 条块且伴随全 GPU 断流 |

### 高频面试追问
1. **Q：为什么网上很多教程教人每步训练结束都调用 `torch.cuda.empty_cache()`，实际工程中却严禁这么做？**
   - **A**：① **`empty_cache()` 并不能防止真 OOM**——PyTorch 在即将 OOM 时本来就会自动触发内部缓存回收重试；② **极其破坏性能**——`empty_cache()` 会把缓存池里所有未使用的 Segment 全部调用 `cudaFree` 退回驱动，触发**隐式全卡同步**并导致下一轮迭代被迫重新走昂贵的内核态 `cudaMalloc`；唯一合法场景是 PyTorch 进程即将把显存让给同一 GPU 上的其他独立进程或非 PyTorch 库（如 TensorRT/CuPy）。
2. **Q：`expandable_segments:True` 这么强，有什么副作用或不能用的场景吗？**
   - **A**：① 物理页最小粒度受限于驱动（通常 2MB），极小模型下可能略有粒度尾差；② **跨进程共享限制**：传统 64B `cudaIpcMemHandle_t` 不支持 VMM 映射的显存（需要驱动支持 POSIX FD/Fabric 句柄），因此部分依赖旧式 CUDA IPC 的多进程库或旧版驱动在开启后可能不兼容；③ 在 Windows WDDM 上不支持 VMM（仅 Linux 与 Windows TCC 支持）。
3. **Q：手写高性能 C++ 推理框架时，`cudaMallocAsync` 已经很强了，还需要自己写自定义内存池（如 Day 29 静态规划器）吗？**
   - **A**：需要区分场景。对于**动态图/不确定 Shape** 的在线服务，`cudaMallocAsync` 配合调大 `ReleaseThreshold` 是极佳的零维护方案；但对于**静态计算图推理（如 TensorRT）**，离线 Static Memory Planner 拥有“未来上帝视角”，能把峰值显存压到全局理论最优（比任何在线贪心分配器再省 15%~30%），且固定偏移指针天然兼容 **CUDA Graph**（虽然 CUDA 11.4+ 也支持 Graph 内嵌异步分配节点，但静态预规划依然拥有最低运行时元数据开销）。
