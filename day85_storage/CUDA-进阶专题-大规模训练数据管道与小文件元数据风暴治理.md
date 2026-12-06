# CUDA 进阶专题：大规模训练数据管道与小文件元数据风暴治理

> 基础实验见 [Day 85 README](./README.md) · 关联模块 [Day 79 训练 Profiling](../day79_train_profiling/README.md) · [Day 84 异步 Checkpoint](../day84_checkpoint/README.md) · [Day 86 GDS](../day86_gpudirect_storage/README.md)

多模态或大模型预训练集群中，底层并行存储（Lustre / GPFS / 3FS）标称带宽高达 TB/s，GPU 利用率却经常在 20%–95% 剧烈锯齿抖动。90% 的元凶不是数据面带宽不足，而是**海量小文件引爆的元数据风暴（Metadata Storm）**，或主机侧 **PyTorch DataLoader 的 CoW / 锁页 / NUMA 隐性陷阱**。

---

## 一、元数据风暴解剖：百万小文件如何击穿 MDS？

并行文件系统将**元数据面（MDS/MDT）**与**数据面（OSS/OST）**解耦。读取一张 30 KB 小图，真正的数据搬运微不足道，却会触发沉重的 POSIX 元数据 RPC 链路：

```text
单次 30KB 小文件读的 POSIX 放大开销:
Worker ──(1) path lookup / stat() ──▶ MDS (查目录树 + 申请 LDLM 分布式读锁)
       ◀─(2) inode + OST 条带布局 ── MDS
       ──(3) open() + atime 更新 ───▶ MDS (未挂载 noatime 时还引发元数据写放大!)
       ──(4) read(30KB) ────────────▶ OST (远未打满网络 MTU 与 NVMe 队列深度)
       ──(5) close() + 释放锁 ──────▶ MDS
```

当 512 台机器 × 64 Worker（**32,768 并发进程**）同时扫百万级文件目录时：
1. **MDS IOPS 瞬时打爆**：单 MDT 上限约 10–30 万 ops/s，3 万进程每人每秒仅读 10 个文件即击穿上限，拖垮整个集群的 `ls` 与 Checkpoint 写盘；
2. **LDLM 分布式锁震荡**：高并发 `readdir()/stat()` 引发频繁锁回收（Lock Revocation），延迟从微秒恶化至秒级；
3. **预读失效**：随机小 I/O 彻底破坏 OS Page Cache 与存储阵列顺序预读。

---

## 二、顺序 Shard 打包选型：WebDataset vs Mosaic MDS vs Parquet

治理铁律：**将小文件离线打包为 128 MB – 512 MB 的连续大 Shard**（过小仍增文件数，过大导致 Worker 负载不均与缓存膨胀）：

| 维度 | WebDataset (`.tar`) | Mosaic StreamingDataset (`.mds`) | Apache Parquet |
| :--- | :--- | :--- | :--- |
| **底层结构** | 标准 POSIX TAR 顺序流 | 二进制 Shard + `index.json` 偏移索引 | 列式存储 + Row Group + 压缩统计 |
| **随机定位** | 不支持（顺序扫 + 内存 Shuffle Buffer） | **O(1) 字节偏移精确随机 Seek** | 支持 Row Group 剪枝与列裁剪 |
| **Mid-Epoch 续训** | 难精确到样本级 | **原生确定性 O(1) 断点续训** | 需上层框架（Ray Data 等）管理状态 |
| **典型场景** | 海量图文/视频流式训练（CLIP/SD） | **LLM 预训练、高故障率万卡集群** | 需按列过滤拼接的多模态/结构化数据 |

---

## 三、PyTorch DataLoader 深层调优与四大隐性陷阱

1. **`fork()` Copy-on-Write 内存爆炸（CPython Refcount 陷阱）**：
   在 `Dataset.__init__` 用 Python `list[str]` / `dict` 存千万条路径，`fork()` 后子进程哪怕**只读**元素也会修改 `ob_refcnt` 引用计数，触发 Linux 写时复制（CoW），8 个 Worker 把 Host RAM 撑爆 OOM。
   - **根治**：改用**无引用计数的紧凑连续内存**——如 `np.ndarray`/`torch.Tensor` 字节池+偏移表，或只读 **PyArrow / LMDB / mmap** 索引。
2. **`pin_memory=True` 与锁页上限**：
   `num_workers × prefetch_factor` 过大会让单线程 `pin_memory_thread` 成为瓶颈，且锁页内存不可 Swap，易触及 `ulimit -l` / cgroup 限制引发 OOM Killer。推荐 `prefetch_factor=2~4` + 独立 CUDA Preload Stream 配合 `non_blocking=True`。
3. **跨 NUMA 访问致 H2D 带宽腰斩**：
   双路服务器中若 GPU 0 的 Worker 被调度到 NUMA 1 解码并分配 Pinned 内存，H2D 必须穿越跨 Socket UPI/xGMI 总线。须在 `worker_init_fn` 绑定与 `local_rank` 对应的 CPU NUMA 亲和性（`os.sched_setaffinity` / `numactl`）。
4. **CPU 图像/视频解码打满**：
   多模态场景 CPU 跑 `PIL/cv2` 常先于存储饱和，应切换 **NVIDIA DALI**（利用 GPU 硬件 NVJPEG/NVDEC 异步解码）或离线预 Tokenize。

---

## 四、确定性 Mid-Epoch 断点续训（Resumable Shuffling）

万卡集群每几小时重启一次，若从头跳过几百万 Batch 耗时极长，重新打乱又会导致样本重复引发 Loss Spike。工业界（PyTorch `StatefulDataLoader` / Mosaic MDS）通过**确定性伪随机置换 + 游标状态持久化**实现 O(1) 恢复：

```python
class ResumableShardSampler:
    def __init__(self, total_samples: int, seed: int, world_size: int, rank: int):
        self.total, self.seed, self.world_size, self.rank = total_samples, seed, world_size, rank
        self.epoch, self.cursor = 0, 0  # 随模型 Checkpoint 一同保存

    def state_dict(self): return {"epoch": self.epoch, "cursor": self.cursor}
    def load_state_dict(self, s): self.epoch, self.cursor = s["epoch"], s["cursor"]

    def __iter__(self):
        # 生产级可用 Feistel/Philox 双射 O(1) 算第 i 个映射，避免 O(N) 内存
        perm = torch.randperm(self.total, generator=torch.Generator().manual_seed(self.seed + self.epoch))
        for idx in perm[self.rank :: self.world_size][self.cursor :]:
            self.cursor += 1
            yield idx.item()
```

---

## 五、生产诊断命令与高频面试追问

| 故障现象 | 诊断命令 | 判读标准 |
| :--- | :--- | :--- |
| **DataLoader 阻塞空泡** | PyTorch Profiler / `nsys` | CPU 侧 `enumerate(loader)` 长停顿，GPU Stream 全空 |
| **小文件 IOPS 瓶颈** | `iostat -xm 1` / `lctl get_param mdc.*.stats` | `await` 高、`%util≈100%` 但 `rMB/s` 极低 |
| **高频元数据 RPC** | `strace -c -p <worker_pid>` | `openat`/`newfstatat`/`getdents64` 占比畸高 |
| **Worker CoW 膨胀** | `grep -E "Rss\|Pss\|Private_Dirty" /proc/<pid>/smaps_rollup` | 各 Worker `Private_Dirty` 均达数 GB → Python 容器 CoW |

### 高频面试追问
1. **问：WebDataset 内存 Shuffle Buffer 设太小有什么风险？**
   **答**：若数据打包前按类别聚合，小 Buffer 无法跨类别充分混洗，会导致单 Batch 内样本高度同质、梯度方差畸变。须在离线打包前全局粗打乱，并开启多 Shard 并发交错读。
2. **问：数据已打包为大文件且 `num_workers=8`，GPU 利用率仍低，排查顺序？**
   **答**：按数据流逐级排查：① `fio` 测底层存储持续读带宽；② `htop` 看 CPU 解码/预处理是否打满（换 DALI）；③ 查 `/dev/shm` 容量与 `pin_memory_thread` 队列阻塞；④ 核查 Worker-GPU NUMA 亲和性与 `non_blocking=True` 异步拷贝。
