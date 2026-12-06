# CUDA 进阶专题：单机多卡拓扑、P2P DMA 与 NUMA 亲和性

> 本专题是 [Day 25 README](./README.md) 的硬件与系统底层延伸。基础 `cudaSetDevice` 上下文切换与数据切分请直接参阅主教程；下文聚焦单机多卡的物理互连拓扑判读、P2P DMA 硬件路径、UVA/ACS 隐式陷阱与 CPU NUMA 亲和性调优。
>
> **关联天数**：[Day 10 CUDA 流](../day10_streams/README.md) · [Day 33 CUDA IPC](../day33_cuda_ipc/README.md) · [Day 39 NCCL AllReduce](../day39_nccl_allreduce/README.md) · [Day 82 互连架构](../day82_interconnect/README.md)

---

## 1. 读懂 `nvidia-smi topo -m`：从拓扑标签看穿物理跳数

在多卡服务器上，两张 GPU 之间并非“一律平等”。通信路径每多跨越一级桥接芯片（PCIe Switch → CPU Root Complex → 跨路互连 QPI/UPI/xGMI），延迟和有效带宽都会断崖式恶化。`nvidia-smi topo -m` 直接暴露了每对设备之间的真实物理链路：

```text
                    双路 CPU 服务器典型多卡拓扑（PCIe + NVLink 混合）
   ┌──────────────────────── NUMA Node 0 ────────────────────────┐
   │        [ CPU Socket 0 ] ═════ UPI / xGMI ═════ [ CPU Socket 1 ]
   │          /          \                            /          \
   │   [PCIe Switch 0]  [PCIe Switch 1]        [PCIe Switch 2]  [PCIe Switch 3]
   │      /      \         /      \               /      \         /      \
   │   GPU0 ═NV#═ GPU1   GPU2 ═NV#═ GPU3        GPU4 ═NV#═ GPU5   GPU6 ═NV#═ GPU7
   └─────── PIX ─────────── PXB(同Switch) ─── PHB(同Socket) ─────── SYS(跨Socket) ──┘
```

| 拓扑标识 | 物理含义 | 典型跳数路径 | P2P 直通能力与性能特征 |
| :--- | :--- | :--- | :--- |
| **`NV#`** | `#` 条 NVLink 通道直连（或经 NVSwitch） | GPU ↔ NVLink ↔ GPU | **最优**：绕过 PCIe，H100 NVLink 4.0 双向达 900 GB/s，延迟 < 2 µs |
| **`PIX`** | 同一单级 PCIe Switch 下 | GPU ↔ 1×PCIe Switch ↔ GPU | **优秀**：PCIe P2P 直通，不经 CPU Root Complex，接近单链路峰值 |
| **`PXB`** | 跨越多个 PCIe Switch（仍在同一 Root Complex 下） | GPU ↔ Switch ↔ Switch ↔ GPU | **良好**：可 P2P 直通，但存在多级转发延迟与带宽争抢 |
| **`PHB`** | 同一 PCIe Host Bridge（同 CPU Socket 不同 Root Port） | GPU ↔ CPU Root Complex ↔ GPU | **受限**：取决于芯片组对 Peer-to-Peer 事务转发的支持，带宽常明显衰减 |
| **`NODE`** | 同一 NUMA 节点内跨越主桥（如多 IOD 架构的 AMD EPYC） | GPU ↔ Infinity Fabric(同节点) ↔ GPU | **一般**：片内互连转发，延迟高于 PIX |
| **`SYS`** | 跨越不同 NUMA 节点（跨 CPU Socket 的 UPI/xGMI） | GPU ↔ RC0 ↔ UPI/xGMI ↔ RC1 ↔ GPU | **最差**：多数平台禁止 PCIe P2P，退化为 Host-Staged 拷贝且争抢跨路带宽 |

> **工程直觉**：在 8 卡 PCIe 机器上，若任务只需 2 张或 4 张卡，**务必通过 `CUDA_VISIBLE_DEVICES` 选择同 `PIX`/`PHB`（同一 NUMA 节点）内的卡**；随意挑跨 `SYS` 的两张卡做 AllReduce，吞吐可能直接腰斩。

---

## 2. P2P DMA vs Host-Staged Copy：硬件路径与 BAR1 机制

当执行 `cudaMemcpyPeerAsync(dst, dstDev, src, srcDev, bytes, stream)` 或在 Kernel 内跨卡直接解引用指针时，驱动根据两卡是否开启 P2P 走截然不同的两条数据通路：

```text
[路径 A：P2P DMA（启用 cudaDeviceEnablePeerAccess）]
  GPU0 显存 ──(DMA Engine)──► PCIe TLP / NVLink Packet ──► GPU1 BAR1 窗口 ──► GPU1 显存
  特点：零主机内存占用、不消耗主机 DDR 带宽、单次 PCIe/NVLink 事务

[路径 B：Host-Staged Copy（未启用或硬件不支持 P2P）]
  GPU0 显存 ──(D2H)──► Host Pinned Bounce Buffer (DDR) ──(H2D)──► GPU1 显存
  特点：PCIe 流量翻倍、占用 CPU 内存带宽、引入额外分段流水线延迟
```

### 2.1 启用 P2P 的正确范式（单向性陷阱）

`cudaDeviceEnablePeerAccess(peerDev, 0)` 是**单向授权**：在 `dev0` 上下文启用对 `dev1` 的访问，只允许 `dev0` 的 Kernel/DMA 访问 `dev1`，反之需要对称开启。

```cpp
// 查询并开启双向 P2P（注意：同一对设备重复调用会返回 cudaErrorPeerAccessAlreadyEnabled）
void enable_bidirectional_p2p(int dev0, int dev1) {
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, dev0, dev1);
    cudaDeviceCanAccessPeer(&can10, dev1, dev0);

    if (can01 && can10) {
        cudaSetDevice(dev0);
        cudaError_t err = cudaDeviceEnablePeerAccess(dev1, 0);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) { /* handle */ }
        cudaGetLastError(); // 清理 AlreadyEnabled 状态

        cudaSetDevice(dev1);
        err = cudaDeviceEnablePeerAccess(dev0, 0);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) { /* handle */ }
        cudaGetLastError();
    }
}
```

### 2.2 BAR1 窗口与 PCIe ACS 隐式杀手

1. **BAR1（Base Address Register 1）容量限制**：PCIe P2P 本质是把目标 GPU 的显存映射到 PCIe 地址空间的 BAR1 窗口，源 GPU 发起指向该物理地址的 TLP（Transaction Layer Packet）。旧平台若未在 BIOS 开启 **Above 4G Decoding / Resizable BAR**，BAR1 窗口可能仅 256 MB，导致大显存 P2P 频繁重映射或退化。
2. **PCIe ACS（Access Control Services）拦截**：虚拟化环境（IOMMU/VT-d 开启时）常默认启用 PCIe Switch 上的 ACS 比特位，**强制所有 P2P TLP 必须绕道上传至 CPU Root Complex 进行安全检查再下发**！结果就是 `nvidia-smi topo -m` 看似 `PIX`，实测 P2P 带宽却暴跌 40%~70%。生产集群通常需通过 `setpci` 关闭 PCIe Switch 端口的 ACS Redirect 位（需系统管理员权限）。

---

## 3. UVA（统一虚拟寻址）与直接跨卡 Load/Store

在 64 位 Linux/Windows（TCC 模式）下，所有支持 UVA 的 GPU 与主机 Pinned Memory 共享**同一个互不重叠的 64 位虚拟地址空间**。

- **优势**：调用 `cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream)` 时，CUDA Runtime 仅凭指针地址范围就能自动判定传输方向（H2D / D2H / D2D / P2P），无需手工传 `cudaMemcpyKind`。
- **Kernel 内 Direct P2P Load/Store 的细粒度陷阱**：开启 P2P 后，GPU0 的 Kernel 可以直接 `float v = remote_ptr[tid]` 读取 GPU1 显存。这在**延迟敏感的细粒度通信**（如 NCCL LL/LL128 协议、NVSHMEM）上比显式 `cudaMemcpyPeerAsync` 更快，但切记：
  - **PCIe 上尽量做 P2P Write（Posted 事务），避免 P2P Read（Non-Posted 事务）**：PCIe 读请求需要等待远端返回 Completion 包，往返延迟极高且易打满未完成请求队列；而写请求发完即继续执行，吞吐差距可达 2~3×。
  - **写后可见性**：跨卡直接写入后，必须执行 `__threadfence_system()`（而非仅 `__threadfence()`），确保写操作穿透本地 L2 并刷出至远端系统域，否则对端 GPU 轮询标志位可能读到乱序数据。

---

## 4. CPU NUMA 亲和性与 Pinned Memory 本地化

多卡程序即使 GPU 间通信完美，**主机端 H2D/D2H 数据供给**仍常因 NUMA 错配沦为瓶颈。

- **现象**：进程线程跑在 CPU Socket 1 上，分配的 `cudaHostAlloc` Pinned Memory 落在 NUMA Node 1 的物理内存条上，却向挂载在 NUMA Node 0 的 GPU0 拷贝数据。此时所有数据必须先跨 UPI/xGMI 总线再到 GPU0，带宽直接损失 30%~50%，且与 Socket 1 上的其他 GPU 互相干扰。
- **最佳实践三步曲**：
  1. 用 `nvidia-smi topo -m` 查看每张 GPU 对应的 `CPU Affinity` 和 `NUMA Affinity` 列。
  2. 多进程架构（如 DDP / 推理 Worker）中，每个 Rank 启动时通过 `numactl --cpunodebind=N --membind=N` 或 Linux `sched_setaffinity()` + `set_mempolicy(MPOL_BIND)` 将自身绑定到目标 GPU 所属的 NUMA 节点。
  3. **先绑定 NUMA，再分配 Pinned Memory**：Linux 默认采用 First-Touch 策略分配物理页，务必在目标 NUMA 绑定的线程中执行 `cudaHostAlloc` / `malloc` 并初始化，确保物理页真正落在本地内存控制器上。

---

## 5. Profiling 验证与高频面试追问

### 如何用 Nsight Systems (`nsys`) 验证 P2P 是否真正生效？
在 `nsys` 时间线的 CUDA HW 轨道中，观察跨卡拷贝的事件标签：
- 若显示 **`[CUDA memcpy PtoP]`** 且吞吐接近 PCIe Gen4 (~25 GB/s) / Gen5 (~50 GB/s) 或 NVLink 峰值，说明走通了真 P2P DMA；
- 若退化为成对出现的 **`[CUDA memcpy DtoH]` + `[CUDA memcpy HtoD]`**，则说明 P2P 未启用、硬件拓扑阻断（如跨 `SYS`）或驱动版本/容器权限（Docker 未挂载共享拓扑）导致了 Host-Staged 回退。

### 高频面试追问
1. **Q：为什么单机 8 卡训练时，主流框架（PyTorch DDP）普遍采用“一卡一进程”而非“单进程多线程控制 8 卡”？**
   - **A**：除了避开 Python GIL 锁竞争，底层 CUDA Runtime 的 `cudaSetDevice` 虽是线程局部状态，但大量驱动锁与内存分配器锁在单进程内会争用；更重要的是，**一卡一进程可以干净地把每个进程通过 `numactl` 精确绑定到各自 GPU 对应的 NUMA 节点与本地内存**，彻底消除跨 Socket 访存干扰，且天然与 NCCL / CUDA IPC 协同。
2. **Q：`cudaMemcpyPeerAsync` 传入的 `stream` 属于 `srcDev` 还是 `dstDev`？会影响性能吗？**
   - **A**：CUDA 允许传入任意一侧设备的 Stream（Runtime 会插入隐式跨设备同步语义），但在 PCIe 平台上通常建议绑定在**发起写入的 `srcDev` 流**上（利用 Posted Write 特性），并配合 `cudaEventRecord` + `cudaStreamWaitEvent` 显式管理两卡之间的读写依赖，避免隐式全设备阻塞。
3. **Q：为什么开启 P2P 后，在 Kernel 中直接读远端卡显存的带宽远低于 `cudaMemcpyPeerAsync`？**
   - **A**：一是 GPU Copy Engine（DMA 引擎）专门面向大块连续突发传输优化，能持续打满链路流水线；二是 Kernel 发起的 P2P Read 是 Non-Posted 事务，受限于 SM 挂起读请求数量和数百周期的 PCIe 往返延迟（在 `ncu` 中表现为极高的 `Long Scoreboard` 停顿）。
