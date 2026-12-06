# CUDA 进阶专题：生产 GPU 故障诊断手册（Xid · Watchdog · NaN）

> 基础排障见 [Day 88 README](./README.md) · 关联模块 [Day 82 网络与 RDMA](../day82_interconnect/README.md) · [Day 84 异步 Checkpoint](../day84_checkpoint/README.md) · [Day 93 代码审阅与 Sanitizer](../day93_ai_code_review_lab/README.md)

README 梳理了单机调试工具入口；但在百卡/万卡生产集群中，真正考验 AI Infra 工程师的是**5 分钟内精准定性：这是硬件坏卡（需剔除 RMA）、集群网络丢包（NCCL Hang），还是训练数值崩溃（NaN / Loss Spike）**。本文沉淀一线值班排障标准作业手册（SOP）。

---

## 一、高频 NVIDIA Xid 错误码速查与处置决策表

当任务异常退出或卡死时，第一步永远是查节点内核日志 `dmesg -T | grep -iE "NVRM: Xid|SXid"`（或 DCGM 监控告警）。以下 7 个 Xid 覆盖 95% 生产事故：

| Xid 码 | 官方名称与底层含义 | 根因归属 | 生产处置 SOP |
| :--- | :--- | :--- | :--- |
| **Xid 13** | Graphics Engine Exception | **软件/算子 Bug**（非法指令、未对齐访问、SM 异常） | 查最近上线的自定义 CUDA/Triton Kernel，用 `compute-sanitizer` 复现 |
| **Xid 31** | GPU Memory Page Fault | **软件越界访存**（非法指针/野地址触发 MMU 缺页） | **非硬件故障，勿误报修！** 用 `CUDA_LAUNCH_BLOCKING=1` + `memcheck` 抓越界 Kernel |
| **Xid 48** | Double-Bit ECC Error (DBE) | **HBM 硬件不可纠正错误**（双比特翻转） | 立即隔离该卡并 drain 节点，执行 `nvidia-smi --gpu-reset` 或重启触发行重映射 |
| **Xid 63 / 64** | Row Remapping Event / Failure | **HBM 坏行隔离**：63=有待重启修复的新坏行；**64=备用行耗尽** | 63 需调度排空后重启；**出现 64 直接下线走硬件 RMA 换卡** |
| **Xid 74** | NVLink Error | **NVLink 链路瞬断/CRC 错误** | 跑 `nvidia-smi nvlink -e` 查重传/CRC 暴涨通道，排查主板金手指/NVSwitch |
| **Xid 79** | GPU has fallen off the bus | **PCIe 致命掉卡**（供电骤降、过热保护、主板/PCIe 槽故障） | `nvidia-smi` 直接卡死或少卡；必须冷重启节点，复发即报修硬件 |
| **Xid 94 / 95** | Contained / Uncontained ECC | A100/H100 细粒度硬件隔离：94 仅杀受影响进程；**95 须重置全卡** | 94 可自动重拉作业；95 须排空整机重启并纳入坏卡观察名单 |

> **关键判别**：`dmesg` 看到 `Xid 31` 伴随 PyTorch `CUDA error: an illegal memory access`，99% 是代码越界（如词表 ID 超出 Embedding 范围、PagedAttention 页表越界）；而 `Xid 48/64/79/95` 是明确硬件故障，必须联动调度器自动给节点打污点（Taint）踢出集群。

---

## 二、NCCL Watchdog 超时（Hang）三步定界法

多机训练报 `Watchdog caught collective operation timeout: WorkNCCL(SeqNum=...) ran for 600000 ms` 时，**千万别盲目调大 Timeout**！核心目标是找出到底是**哪张卡慢了、哪张卡漏调了，还是网络断了**。

### Step 1：开启 PyTorch Flight Recorder（黑匣子飞行记录仪）
PyTorch 2.3+ 内置极低开销的环形通信日志，超时瞬间自动将所有 Rank 最近完成的和正卡住的 Collective 导出为 JSON：

```bash
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576        # 开启环形缓冲记录每次 NCCL 集合通信
export TORCH_NCCL_DUMP_ON_TIMEOUT=1                # 超时自动落盘各 Rank 现场快照
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/shared/nccl_trace_rank_
```

### Step 2：比对全集群 `SeqNum` 快速归因
```text
汇总所有 Rank 导出的 Flight Recorder 最后一条记录:
├─ 情况 A: 99% Rank 卡在 SeqNum=4201 (STARTED), 仅 Rank 17 还停在 SeqNum=4200 (FINISHED)
│          ▶ 根因: Rank 17 是慢节点(Straggler)或死锁在 CPU 侧(如 DataLoader/GC/写盘)!
│          ▶ 动作: 立刻对 Rank 17 执行 `py-spy dump --pid <PID>` + `nvidia-smi` 看降频/ECC!
├─ 情况 B: Rank 0..31 等 AllReduce(shape=1024), Rank 32..63 发 AllReduce(shape=2048) 或少进分支
│          ▶ 根因: 条件分支不对齐（常见于动态路由 MoE、早停判断未全局同步）!
└─ 情况 C: 所有 Rank 都已进入 SeqNum=4201 且状态均为 STARTED，GPU 利用率 100%（NCCL 自旋等包）
           ▶ 根因: 底层网络丢包/PFC 死锁/光模块闪断! 立刻查交换机与 `ethtool -S` 计数!
```

---

## 三、NaN 与 Loss Spike 系统化定位：二分法与数值遥测

大规模 BF16/FP16 预训练中，单次 Loss Spike 往往是**梯度爆炸、坏样本（脏 Token）或混合精度溢出**共同作用的结果：

1. **轻量级在线遥测（必埋指标）**：每步记录全局 `grad_norm`、每层参数/梯度的 `max(abs(x))`、以及 Adam `exp_avg_sq`（二阶矩）极值。真正出 NaN 的前 5–20 步，往往已有某层 `grad_norm` 飙升 10× 的前兆。
2. **数据与算子确定性二分**：
   - 从故障前最近 Checkpoint 加载，开启 `torch.use_deterministic_algorithms(True)` 锁定微批次顺序；
   - **二分法剔除 Batch**：将出问题的 Global Batch 拆为前后半批分别重放，3–5 步即可揪出是否包含异常超长/全 Padding 脏样本；
   - **二分法切换精度**：若切回 FP32 后 NaN 消失，优先检查三大高频溢出源：① **FP16 动态范围上限 65,504**（Attention $QK^T$ Logits 过大，改 BF16 或加 **QK-Norm / z-loss**）；② **LayerNorm / RMSNorm `rsqrt(var + eps)`** 在 FP16 下 `eps=1e-6` 下溢为 0（须强制 FP32 规约）；③ **CrossEntropy `log(0)`**（忽略标签 `-100` 掩码错位）。

---

## 四、非交互式 GPU Coredump 与 `cuda-gdb` 事后验尸

线上作业不能挂着交互式 `cuda-gdb` 跑几天。生产标配是**异常发生时自动吐轻量 GPU Coredump**，再离线分析：

```bash
# 1. 训练启动脚本开启轻量 GPU Coredump（跳过海量未改动全局显存，避免几百 GB 写爆磁盘！）
export CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1
export CUDA_COREDUMP_SHOW_PROGRESS=1
export CUDA_COREDUMP_FILE="/mnt/coredumps/gpu_core.%h.%p"
export CUDA_COREDUMP_GENERATION_FLAGS="skip_nonrelocated_elf_images,skip_global_memory"

# 2. 离线加载 GPU Coredump 精准定位崩溃指令与线程坐标（编译 Kernel 时需带 -lineinfo）
cuda-gdb -ex "target cudacore /mnt/coredumps/gpu_core.node03.12345" \
         -ex "info cuda exceptions" \
         -ex "info cuda warps" \
         -ex "bt"
```

---

## 五、高频面试追问

1. **问：为什么多卡 NCCL Hang 时，`nvidia-smi` 经常显示所有 GPU 利用率都是 100%，但功耗却很低（比如 H100 只有 120W）？**
   **答**：因为 NCCL 的集合通信 Kernel 在 GPU SM 上采用**自旋轮询（Polling）**等待远端 RDMA 网卡或对端 GPU 的完成标志位。SM 虽然一直在跑空转循环（`nvidia-smi` 统计 Active Cycle = 100%），但 Tensor Core 完全闲置，所以表现为典型的**“高利用率 + 低功耗”死等特征**——这是区分“正常重计算”与“通信卡死”的第一直觉信号。
2. **问：如何区分线上出现的 `CUDA error: an illegal memory access` 是用户代码越界还是 GPU 硬件 HBM 故障？**
   **答**：查 `dmesg` 的 Xid 码：① 伴随 **Xid 31** 且能在其他健康节点用相同输入稳定复现 → 100% 软件越界；② 伴随 **Xid 48 / 64 / 94 / 95** 或 `nvidia-smi -q -d ECC` 中 `Uncorrectable ECC > 0`，且换节点后不再复现 → 硬件显存故障，需隔离该卡。
