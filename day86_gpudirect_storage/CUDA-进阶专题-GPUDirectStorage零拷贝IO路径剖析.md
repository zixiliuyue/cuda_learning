# CUDA 进阶专题：GPUDirect Storage (GDS) 零拷贝 I/O 路径剖析

> 基础原理见 [Day 86 README](./README.md) · 同源技术见 [Day 82 GPUDirect RDMA](../day82_interconnect/README.md) · 上游场景见 [Day 84 异步 Checkpoint](../day84_checkpoint/README.md) · [Day 85 存储管道](../day85_storage/README.md)

README 宏观对比了“两跳”与“一跳”；生产落地 GDS 时真正决定成败的是：**Linux Page Cache 隐性拷贝链路、`nvidia-fs` BAR1 映射机制、PCIe 拓扑不满足时的静默回退（Compatibility Mode），以及何时 GDS 反不如传统路径**。

---

## 一、四段 POSIX 拷贝 vs 直通 DMA 路径解剖

传统 POSIX `read()` 读文件进 GPU 实际经历 **3 次内存拷贝 + 2 次主机内存总线往返**，并非简单的两次：

```text
【传统 Buffered POSIX read()】（CPU 与 DDR 带宽双重打满）
NVMe ──DMA──▶ [OS Page Cache] ──CPU memcpy──▶ [User Buf] ──CPU memcpy──▶ [Pinned Buf] ──DMA──▶ GPU HBM

【O_DIRECT + Pinned】（绕过 Page Cache，仍经主机 DDR 与两段 PCIe）
NVMe ──DMA──▶ [Pinned Host Bounce Buffer] ──DMA──▶ GPU HBM

【GPUDirect Storage (cuFileRead)】（纯单跳 P2P DMA，CPU 仅下发控制指令）
NVMe / RNIC ════════════ PCIe Switch P2P DMA (via BAR1) ════════════▶ GPU HBM
                                  ▲
                     nvidia-fs.ko 将 GPU BAR1 物理页注册为 DMA 目标
```

- **`libcufile.so`**：用户态提供 `cuFileBufRegister`（预先锁定显存页表）与 `cuFileRead/cuFileReadAsync`（支持绑定 CUDA Stream 异步执行）；
- **`nvidia-fs.ko`**：内核态拦截带 `O_DIRECT` 的文件描述符，将 GPU BAR1 物理地址暴露给 NVMe / Lustre / GPFS / WekaFS 驱动，直接由存储控制器 DMA 写入显存。

---

## 二、PCIe P2P 拓扑约束与“静默回退”陷阱

以下任一条件不满足时，`cuFile` 会静默退回 **Compatibility Mode（经 CPU Bounce Buffer 中转）**：

| 约束条件 | P2P 直通要求 | 退化/掉速根因 |
| :--- | :--- | :--- |
| **PCIe 拓扑** | NVMe/NIC 与 GPU 同挂一颗 **PCIe Switch (`PIX`)** | 跨 CPU Root Complex (`PHB`/`SYS`) 常受限或被硬件禁用 |
| **ACS / IOMMU** | 关闭 Switch 下行端口 **ACS**，IOMMU 设为 `iommu=pt` | 开启 ACS 强迫 P2P 流量绕道 Root Complex，吞吐腰斩 |
| **文件标志与对齐** | 强制 **`O_DIRECT`** + 偏移与长度 **4 KB 对齐** | 非对齐或未设 `O_DIRECT` 自动回退 POSIX |
| **BAR1 窗口** | BIOS 开启 **Above 4G Decoding + Resizable BAR** | 旧机仅 256 MB BAR1 窗口，无法大块映射显存 |

---

## 三、何时 GDS 胜出 vs 反不如传统路径？

| 负载特征 | GDS 表现 | 根因与选型建议 |
| :--- | :--- | :--- |
| **大块顺序读写（≥ 1 MB）**：70B+ Safetensors 权重冷加载、万亿 Checkpoint、NVMe KV Cache 卸载 | **大胜（1.8×–3× 吞吐，CPU 占用降 80%+）** | 消除 DDR 瓶颈，8×NVMe RAID0 可直压 50+ GB/s 入 HBM |
| **小块随机读（4–64 KB）** | **不如 POSIX** | 每次 `cuFileRead` 有提交延迟且无 OS 预读合并；须先打包 Shard |
| **热数据（已在主机 Page Cache 中）** | **远慢于传统内存拷贝** | DDR5 带宽远高于 NVMe；热重启直接从主机 Page Cache 走 Pinned H2D 更快 |

---

## 四、核心代码骨架与排障命令

```cpp
// 打开必须带 O_DIRECT，初始化阶段一次注册显存避免每次重建 DMA 散列表
int fd = open("/nvme_raid/model.safetensors", O_RDONLY | O_DIRECT);
CUfileDescr_t descr{CU_FILE_HANDLE_TYPE_OPAQUE_FD, {.fd = fd}};
CUfileHandle_t fh;
cuFileHandleRegister(&fh, &descr);
cuFileBufRegister(d_weights, size_bytes, 0);
cuFileReadAsync(fh, d_weights, &size_bytes, &file_off, &dev_off, &bytes_read, stream);
```
> Python 侧直接用 **`kvikio.CuFile`**（RAPIDS 官方封装）。

```bash
# 1. 验证内核模块、文件系统与 P2P 直通状态（首选排障命令）
/usr/local/cuda/gds/tools/gdscheck -p
# 2. 压测真实 GDS (-x 0) vs POSIX 回退 (-x 2) 带宽差
/usr/local/cuda/gds/tools/gdsio -f /nvme0/test.bin -d 0 -w 4 -s 4G -i 1M -x 0 -I 0
/usr/local/cuda/gds/tools/gdsio -f /nvme0/test.bin -d 0 -w 4 -s 4G -i 1M -x 2 -I 0
```

---

## 五、高频面试追问

1. **问：2 TB 内存的 8 卡 H100 节点加载 70B 权重（140 GB），GDS 一定更快吗？**
   **答**：分冷热。**首次冷启动**（数据在盘上）GDS 省去 140 GB 主机内存往返，快 1.5×–2.5×；**热重启**（权重已在 OS Page Cache）直接多线程 Pinned H2D 反而比重新读盘的 GDS 更快。
2. **问：为何绝不能在每次 `cuFileRead` 循环内反复调用 `cuFileBufRegister`？**
   **答**：`cuFileBufRegister` 需内核态锁定 BAR1 物理页并构建 Scatter-Gather 映射表，开销达毫秒级；应预分配固定显存缓冲池一次性注册、循环复用。
