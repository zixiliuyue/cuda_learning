# CUDA 进阶专题：GPU 互联拓扑、NVLink 与 RDMA 拥塞控制深潜

> 基础实验见 [Day 82 README](./README.md) · 前置见 [Day 81 NCCL 算法](../day81_nccl_algorithms/README.md) · 延伸见 [Day 70 TP](../day70_tensor_parallel/README.md) · [Day 86 GDS](../day86_gpudirect_storage/README.md)

千卡/万卡训练的 MFU 天花板往往卡在**域内（Scale-Up）与域间（Scale-Out）物理拓扑及网络拥塞控制**。本文跳过基础带宽排序，深入 PCIe/NVLink 协议代际差异、InfiniBand 与 RoCEv2 的 PFC/ECN/DCQCN 机制、GPUDirect RDMA 硬件条件及 Rail-Optimized 架构。

---

## 一、Scale-Up 代际演进：PCIe vs NVLink & NVSwitch SHARP

PCIe Gen4/5 采用 128b/130b 编码，叠加 TLP 包头、Credit 往返及 BIOS `MaxPayloadSize`(256B/512B) 限制，**实测有效带宽约为线速的 80%–85%**。NVLink 面向细粒度 GPU 访存，支持硬件原子操作与全对分（Full-Bisection）交换：

| 互连标准 | 单向理论 | 双向聚合 | 代表平台 | 关键硬件演进 |
| :--- | :--- | :--- | :--- | :--- |
| **PCIe Gen4 x16** | 31.5 GB/s | ~63 GB/s | A100 PCIe / 4090 | 实测 ~26 GB/s；跨 CPU 经 Root Complex 带宽折半 |
| **PCIe Gen5 x16** | 63.0 GB/s | ~126 GB/s | H100 PCIe / 5090 | 实测 ~54 GB/s；仍远低于 HBM3 (3.35 TB/s) |
| **NVLink Gen3** | 300 GB/s | **600 GB/s** | DGX A100 (8卡) | 6 颗 NVSwitch 提供单机 8 卡无阻塞全互联 |
| **NVLink Gen4** | 450 GB/s | **900 GB/s** | DGX H100 (H800: 400G) | NVSwitch Gen3 引入 **SHARP 网内归约** |
| **NVLink Gen5** | 900 GB/s | **1,800 GB/s** | GB200 NVL72 | 72 卡跨机柜统一 NVLink 域（130 TB/s 聚合） |

**NVLink SHARP（`NCCL_NVLS_ENABLE=1`）核心收益**：传统 Ring AllReduce 每卡收发流量约 $2S$；NVSwitch Gen3+ 由交换芯片 ALU 直接对组播梯度做网内规约并写回，**单卡通信量直接减半至 $1\times S$**，且大幅释放 GPU SM 资源。

---

## 二、Scale-Out 拥塞控制：InfiniBand vs RoCEv2 (PFC + ECN + DCQCN)

RDMA 网卡硬件传输层普遍采用 **Go-Back-N** 重传，**0.1% 丢包即可引发整个窗口回退，导致 AllReduce 尾延迟飙升数倍**。两大技术路线对比：

| 维度 | InfiniBand (NDR 400G) | RoCEv2 (UDP/4791 封装) |
| :--- | :--- | :--- |
| **无损机制** | **链路层硬件 Credit 流控**（逐跳信用计数，天然零丢包） | **PFC (802.1Qbb) + ECN + DCQCN** 协同构建无损以太网 |
| **负载均衡** | 交换机硬件自适应路由（Adaptive Routing） | 传统 ECMP 易五元组 Hash 极化碰撞，需配合喷洒/细粒度路由 |
| **核心风险** | 成本高、厂商绑定（Quantum 交换机） | 水线配置失误易触发 **PFC 拥塞扩散与死锁** |

### RoCEv2 三级水线协同模型

```text
交换机端口队列深度:
0 ── [K_min: ECN概率打CE标] ── [K_max: 100%打CE标] ── [PFC XOFF水线] ── [Buffer满丢包]
               │                       │                      │
               ▼                       ▼                      ▼
       接收端回发 CNP 包         发送端 DCQCN 乘性降速      发 Pause 帧硬刹车
                               R_c <- R_c*(1 - alpha/2)    (最后防线，严控触发)
```

1. **ECN + DCQCN（精细软降速）**：交换机在队列越过 `K_min` 时给 IP 头打 CE 标记 → 接收端 RNIC 回发 **CNP** → 发送端按动态因子 $\alpha$ 乘性降速，空闲后经 Fast Recovery → Additive Increase → Hyper Increase 恢复。
2. **PFC（粗粒度硬刹车）与两大生产灾难**：
   - **Head-of-Line Blocking / Pause Storm**：单个慢节点持续发 Pause 帧会逐跳反压至 Spine，把同优先级健康作业全部冻住；
   - **PFC 死锁**：路由环路或短暂震荡导致多台交换机互相 Pause 形成死锁环。
   - **标配防线**：交换机强制开启 **PFC Watchdog**（连续 Pause 超 100–200ms 立即丢包破环，宁可单流重传，绝不整网锁死）。

---

## 三、GPUDirect RDMA 拓扑绕行与 Rail-Optimized Fat-Tree

### 3.1 绕过 PCIe Root Complex：`PIX` vs `SYS`

```text
[理想 PIX: 同 PCIe Switch]            [劣化 SYS: 跨 NUMA Root Complex]
     CPU Socket 0                       CPU 0 ◀══ UPI/xGMI ══▶ CPU 1
          │ (RC)                          │                      │
   ┌──────┴──────┐                        RC                     RC
   │ PCIe Switch │                        │                      │
   └──┬───────┬──┘                      GPU 0                  NIC 0
    GPU 0 ◀═▶ NIC 0 (Switch内P2P DMA)   (绕行双 RC，带宽折半、延迟翻倍!)
```

跑满 GPUDirect RDMA 的 4 项硬性条件：① **1:1 GPU-NIC 同 PCIe Switch (`PIX`)**；② 加载 **`nvidia-peermem`** 模块将显存 BAR1 映射给 RNIC 注册 MR；③ **关闭 PCIe ACS**（避免虚拟化 IOMMU 强制流量上绕 Root Complex）；④ 确认 NCCL 未因 `NCCL_NET_GDR_LEVEL` 回退到 Host RAM。

### 3.2 为什么万卡集群标配 Rail-Optimized Fat-Tree？

3D 并行中，节点内做 TP=8（走 NVSwitch），跨节点 DP/PP 几乎只在**同编号 GPU 之间通信**（所有节点的 GPU $i$ 互连）。**Rail-Optimized 拓扑**将每机第 $i$ 张网卡统一接入第 $i$ 组 Leaf 交换机（Rail $i$）：
- 同 Rail 内 32 台机器（256 卡的同名 Rank）仅需 **1 跳 Leaf** 完成 DP AllReduce，零 Spine 拥塞；
- 跨 Rail 流量（如 MoE All-to-All）优先在节点内借 900 GB/s NVLink 转给目标编号本地 GPU 再发出，显著降低 Spine 收敛比与 ECMP 碰撞。

---

## 四、生产诊断命令速查与面试深挖

| 排查目标 | 诊断命令 / 变量 | 判读标准 |
| :--- | :--- | :--- |
| **GDR 实测线速** | `ib_write_bw -d mlx5_0 -a --use_cuda=0 -F` | NDR 400G 应达 **~46–48 GB/s**；腰斩则查 ACS/PCIe 降速 |
| **查 PCIe ACS 状态** | `lspci -vvv \| grep -E "Bridge\|ACSCtl"` | 下行端口须为 `SrcValid- ReqRedir-`（关闭态） |
| **查 RoCE PFC/ECN** | `ethtool -S eth0 \| grep -E "pause\|ecn\|cnp"` | `pause` 暴涨即触发 PFC 反压；正常应仅见温和 ECN/CNP |
| **核查 NCCL 真实路径** | `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=NET` | 须见 `NET/IB/.../GDRDMA`，而非 `Socket`/`SHM` |
| **QoS 队列对齐** | `mlnx_qos -i eth0` + `NCCL_IB_TC=106 NCCL_IB_SL=3` | NCCL 流量 DSCP 必须命中交换机无损 Priority 队列 |

### 高频面试追问
1. **问：有了 PFC 防丢包，为何还必须配 ECN + DCQCN？**
   **答**：PFC 按端口优先级“一刀切”停发所有流，频繁触发会导致受害者流阻塞与级联 Pause 风暴；ECN+DCQCN 只对拥塞源流精准降速。水线须严格满足 `K_min < K_max < PFC_XOFF`，让 99% 拥塞由 DCQCN 消化，PFC 仅兜底。
2. **问：云主机 `nvidia-smi topo -m` 显示 `PIX`，但跨机 AllReduce 只有理论带宽一半，排查哪三点？**
   **答**：① 虚拟化/BIOS 开启了 PCIe **ACS** 导致 DMA 绕道 Root Complex；② 未加载 `nvidia-peermem` 或 `NCCL_NET_GDR_LEVEL` 回退走了 Host 内存；③ `lspci` 核查 PCIe 协商是否降速（如降为 Gen3）或网卡/GPU 跨 NUMA 绑核错误。
