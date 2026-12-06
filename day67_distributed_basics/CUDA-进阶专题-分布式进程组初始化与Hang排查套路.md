# CUDA 进阶专题：分布式进程组初始化与 Hang 排查套路

> 本文为 [Day 67 分布式基础](./README.md) 的生产级集群运维与故障诊断深挖专题，跳过基础集合通信语义，直击 **`torchrun` 弹性 Rendezvous（`c10d` / `TCPStore`）握手全链路**、**NCCL 与 Gloo 双平面职责边界**，以及工业界排查**分布式静默 Hang（死锁）的系统化武器库**（`TORCH_NCCL_BLOCKING_WAIT`、`NCCL_DEBUG` 与 PyTorch **Flight Recorder**）。关联阅读：[Day 39 NCCL AllReduce](../day39_nccl_allreduce/README.md)｜[Day 68 DDP](../day68_ddp/README.md)｜[Day 81 NCCL 算法](../day81_nccl_algorithms/README.md)｜[Day 88 故障排查](../day88_troubleshooting/README.md)。

---

## 1. `torchrun` 弹性 Rendezvous 与 `TCPStore` 初始化全链路

当我们执行 `torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=host0:29500 train.py` 时，在业务代码调用 `dist.init_process_group()` 之前和之中，底层经历了严格的三阶段握手：

```
Stage 1: Elastic Rendezvous (torchrun Agent 进程级集合)
  各节点 torchrun agent ──► 连接 rdzv_endpoint (c10d TCPStore / etcd)
       └─ 凑齐 min_nodes..max_nodes 后，分配全局 RANK / WORLD_SIZE / LOCAL_RANK
       └─ 注入环境变量 (MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE, LOCAL_RANK) 拉起 Worker 子进程

Stage 2: c10d TCPStore 建链 (init_process_group)
  Rank 0 启动 Master TCPStore 监听 (MASTER_ADDR:MASTER_PORT)
  Rank 1..N-1 建立 TCP 连接，写入/查询 Key-Value 元数据，完成全局 Barrier

Stage 3: NCCL 通信子延迟初始化 (懒加载！首次集合通信或显式传 device_id 触发)
  Rank 0 调用 ncclGetUniqueId() ──► 写入 TCPStore["nccl_uid"]
  Rank 1..N-1 从 TCPStore 拉取 UniqueId ──► 全员并发执行 ncclCommInitRank()
       └─ 探测拓扑 (NVLink / PCIe / InfiniBand / RoCE) ──► 建立 Ring/Tree 通道
```

> **⚠️ 常见初始化卡死坑**：
> 1. **懒初始化陷阱**：PyTorch 默认不在 `init_process_group("nccl")` 时立刻调用 `ncclCommInitRank`，而是推迟到**第一次调用集合通信时**！若此时漏传 `device_id=torch.device(f"cuda:{local_rank}")` 或漏调 `torch.cuda.set_device(local_rank)`，所有进程都默认绑在 GPU 0 上建链，直接引发 OOM 或死锁。
> 2. **多网卡（Multi-NIC）路由错配**：宿主机同时存在 `docker0`、`lo`、管理网口 `eth0` 与高速 RDMA/IB 口 `bond0`/`ib0`。若未显式指定 `NCCL_SOCKET_IFNAME=bond0` 和 `GLOO_SOCKET_IFNAME=bond0`，进程可能绑定到不可达的虚拟网卡，导致初始化无限挂起直至超时（默认 10~30 分钟）。

---

## 2. 双平面架构：为什么控制面用 Gloo，张量数据面用 NCCL？

大型集群训练（如 FSDP / Megatron / DeepSpeed）中，往往同时并存 NCCL 与 Gloo 两个后端，原因在于二者的硬件定位完全互补：

| 维度 | NCCL（数据面主力） | Gloo（控制面 & CPU 协同） |
|---|---|---|
| **通信载体** | GPU HBM 显存张量（NVLink / NVSwitch / GPUDirect RDMA） | Host CPU 内存与 Python 对象（TCP/IP Socket） |
| **执行方式** | **异步入队 CUDA Stream**（Host 提交即返回，极难立即捕获错位） | 同步阻塞（CPU 线程等待），精准超时报错 |
| **适用操作** | `all_reduce` / `reduce_scatter` / `all_gather` / P2P 激活 | `monitored_barrier`、`broadcast_object_list`、Checkpoint 协调、心跳 |
| **为何不可互代** | 若拿 NCCL 传小元数据/Python dict，需频繁 H2D/D2H 且极易因异步错序卡死整个 CUDA Stream | 若拿 Gloo 传 GB 级梯度，被迫 D2H → TCP → H2D，带宽慢 50x+ |

**工程最佳实践**：使用 `dist.init_process_group(backend="cpu:gloo,cuda:nccl")`（PyTorch 2.x 原生多后端写法），让 GPU 张量自动走 NCCL、CPU 同步控制信号自动走 Gloo，配合 `dist.monitored_barrier(group=gloo_group, timeout=timedelta(seconds=60))` 在关键阶段（如保存 Checkpoint 前）做健康栅栏检查。

---

## 3. 分布式静默 Hang（死锁）系统化排查套路

分布式训练最令人崩溃的故障莫过于：**日志突然停住、程序不报错也不退出、所有卡 `nvidia-smi` 显示 GPU 利用率诡异地飙满 100%（其实是在 NCCL Kernel 里死循环 Spin-Wait 等远端数据！）**。

### 3.1 四大高频 Hang 根因速查

1. **条件分支不对称（Rank 间集合通信序列错位）**：例如 `if loss > threshold: dist.all_reduce(...)`，Rank 3 没进分支而其他 Rank 进了，导致永世死锁；或验证集 `DataLoader` 样本数不能被 `world_size` 整除，末尾最后一个 Batch 部分 Rank 提前结束退出循环。
2. **混合进程组乱序提交**：在 3D 并行（DP + TP + PP）中，Rank 0 先发 TP 再发 DP，Rank 1 先发 DP 再发 TP，形成经典跨组循环等待（AB-BA Deadlock）。
3. **底层网络/硬件丢包静默卡死**：RoCEv2 交换机 PFC/ECN 配置异常、IB 网卡降速或单条 PCIe/NVLink 链路出现 ECC Uncorrectable Error，导致某个 RDMA QP 永远收不到 ACK。
4. **CPU 侧死锁（DataLoader / Fork 冲突）**：在初始化 CUDA/NCCL 之后调用 `multiprocessing` 的 `fork` 方式拉起子进程，直接破坏 CUDA 上下文引发永久挂起（务必使用 `spawn`）。

### 3.2 黄金排错环境变量与 PyTorch Flight Recorder

不要盲目加 `print` 重跑！按以下四步在一次复现内直接锁定元凶：

```bash
# 1. 强开异步错误捕获（PyTorch 2.2+ 统一用 TORCH_NCCL_ 前缀，取代旧版 NCCL_）
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1   # Watchdog 监控超时并主动中断进程打印栈
export TORCH_NCCL_BLOCKING_WAIT=0          # 排错极端难复现同步问题时才临时设为 1（会严重掉性能！）

# 2. 开启 NCCL 拓扑与网络初始化日志（不要开 ALL，会刷屏 GB 日志）
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV      # 排查建链/网卡/RDMA 降级为 Socket 问题

# 3. 杀手锏：开启 PyTorch Flight Recorder（轻量级环形缓冲记录每次集合通信序号与堆栈）
export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576          # 开启约 1MB 环形 Trace 缓冲（几乎零开销）
export TORCH_NCCL_DUMP_ON_TIMEOUT=1                  # 一旦 Watchdog 超时，自动落盘每个 Rank 的飞行记录！
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/tmp/nccl_trace_rank_
```

### 3.3 看懂 Flight Recorder Dump 与现场活体解剖

当发生 Hang 触发 Watchdog 超时后，`/tmp/nccl_trace_rank_<r>` 会落盘每个 Rank 最后执行的集合通信状态（用 `torch/distributed/flight_recorder/fr_trace.py` 一键汇总对齐）：

```
Flight Recorder 跨 Rank 聚合视图示例（一眼锁定罪魁祸首！）：
  PG_name | Seq_ID | Op          | Rank 0     | Rank 1     | Rank 2     | Rank 3
  --------|--------|-------------|------------|------------|------------|------------
  dp_pg   |  1042  | ALLREDUCE   | COMPLETED  | COMPLETED  | COMPLETED  | COMPLETED
  dp_pg   |  1043  | ALLREDUCE   | STARTED    | STARTED    | STARTED    | [MISSING!] ◄── 元凶！
                                                                           Rank 3 压根没提交 Seq 1043！
```

- **如果是 `[MISSING]`**：纯代码逻辑不对称！直接看 Rank 3 的 Python 实时调用栈（挂起现场无需杀进程，直接用 `py-spy dump --pid <pid_of_rank3>` 抓取它正卡在数据读取、死循环还是早退分支）。
- **如果全部 Rank 均为 `STARTED` 且 `kernel_started=True`**：说明全部 Rank 都已发起了通信，问题出在**底层网络/RDMA/NVLink 硬件或单卡异常**；立刻检查 `dmesg | grep -iE "xid|mlx5|nvlink"` 与 `ibstat` 链路状态。

---

## 4. 面试高频深挖 Q&A

1. **Q：为什么分布式训练发生 Hang 时，`nvidia-smi` 经常显示 GPU 利用率是 100%，这说明 GPU 还在疯狂算吗？**
   - **答**：不是！NCCL 的集合通信 Kernel 运行在 GPU SM 上，在等待远端数据到达时采用的是**轮询忙等（Busy-Wait / Spin-Wait）**而不是休眠让出 SM。`nvidia-smi` 统计的 GPU-Util 仅代表「采样窗口内是否有至少一个 Kernel 驻留在 GPU 上」，因此死锁卡在 NCCL Kernel 里时利用率反而永远显示 100%，极易误导新手！必须通过 **功率（Power Draw 跌到待机值 70W 左右）** 识别这是「假 100% 忙等」。
2. **Q：`TORCH_NCCL_BLOCKING_WAIT=1` 和 `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` 有什么区别，为什么生产训练严禁开前者？**
   - **答**：`BLOCKING_WAIT=1` 强迫每个集合通信调用在 Host 端同步阻塞直到 NCCL 完成，彻底摧毁了计算与通信异步重叠（Overlap），训练吞吐断崖式下跌；而 `ASYNC_ERROR_HANDLING=1` 保持正常异步发射，仅由后台 C++ Watchdog 线程以极低开销轮询超时与 NCCL 异步错误码，超时后强杀进程并配合 Flight Recorder 吐出诊断快照，是生产标配。
3. **Q：多机多卡遇到 `NCCL WARN Call to connect returned Connection refused` 或带宽只有 1 GB/s 怎么查？**
   - **答**：查 `NCCL_DEBUG=INFO` 输出中是否出现 `NET/Socket` 替代了 `NET/IB`。若退化为 Socket，说明未识别到 InfiniBand/RoCE 网卡（检查 `ibv_devinfo`、容器是否挂载 `/dev/infiniband` 及 `--ipc=host --net=host`、是否设置 `NCCL_IB_DISABLE=0` 与正确的 `NCCL_IB_HCA`）。
