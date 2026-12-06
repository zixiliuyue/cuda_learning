# CUDA 核心专题：3D 与 4D/5D 混合并行硬件拓扑映射法则

> 导航：[本天实验](./README.md) · [Day 70 TP](../day70_tensor_parallel/CUDA-进阶专题-Megatron张量并行数学等价与通信消除.md) · [Day 71 PP](../day71_pipeline_parallel/CUDA-进阶专题-流水线并行气泡率推导与调度演进.md) · [Day 72 SP/CP](../day72_sequence_parallel/CUDA-进阶专题-序列并行与长上下文ContextParallel辨析.md) · [Day 73 MoE](../day73_moe/CUDA-进阶专题-MoE专家并行AllToAll瓶颈与GroupedGEMM.md) · [Day 81 NCCL 底层](../day81_nccl_algorithms/CUDA-专题-NCCL集合通信算法底层与AlphaBeta推导.md)

---

## 一、万卡集群硬件互连层级：一切映射的物理起点

分布式并行架构设计的本质，是**将不同通信密度的并行维度精准匹配到对应带宽/延迟层级的物理互连中**。

```text
======================= 万卡 GPU 集群三级物理拓扑 =======================
【Tier 3: Spine 交换层】      (跨 Rail / 跨 POD，常有 2:1 收敛比，易拥塞)
          ▲                        ▲
【Tier 2: Rail-Optimized Leaf】(同号 GPU 跨机仅 1 跳直达！无 Spine 争抢)
     [Leaf Rail 0]            [Leaf Rail 7]
       │       │                │       │
    (NIC0)  (NIC0)           (NIC7)  (NIC7)
       │       │                │       │
  Node 0: [GPU0]──...──[GPU7]  ◀═══ NVSwitch 4.0 全互联 (900 GB/s 双向/卡)
  Node 1: [GPU0]──...──[GPU7]  ◀═══ 【Tier 1: 机内 NVLink 域】
```

| 互连层级 | 代表硬件 | 单卡双向有效带宽 | 延迟 | 拓扑核心特性 |
| :--- | :--- | :---: | :---: | :--- |
| **Tier 1：机内 NVLink** | H100 NVLink4 / B200 NVLink5 | **900 / 1800 GB/s** | ~1–2 μs | NVSwitch 无阻塞交换；GB200 NVL72 将此域扩至 **72 卡** |
| **Tier 1'：PCIe 节点** | PCIe Gen5 ×16（无 NVSwitch） | ~100 GB/s（单向~50） | ~5–8 μs | 跨 NUMA 拥塞严重，严禁高 TP |
| **Tier 2：跨机同 Rail** | IB NDR 400G / RoCEv2 (8 NIC/机) | **100 GB/s**（单向 50） | ~5–15 μs | **Rail-Optimized**：Node A GPU $i$ ↔ Node B GPU $i$ 仅 **1 跳 Leaf** |
| **Tier 3：跨机跨 Rail** | 经 Spine 交换机转发 | 受收敛比与 ECMP 制约 | ~15–40 μs | 多对多跨 Rail 易引发 Incast 与尾延迟抖动 |

> **Rail-Optimized 精髓**：若 `TP=8` 填满单机，那么跨机的 `DP / PP / CP` 伙伴**天然全是同号 GPU**，全部命中 1 跳 Leaf Rail，彻底避开 Spine 层拥塞！

---

## 二、五大并行维度通信强度定量排行

按**阻塞通信-计算比与延迟敏感度**从高到低严格排序：

$$\mathbf{TP \;\;>\;\; EP \;\;>\;\; CP \;\;>\;\; DP / FSDP \;\;>\;\; PP}$$

| 排名 | 维度 | 核心原语 | 逻辑通信量 | 重叠难度 | 物理拓扑落点 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **TP (+SP)** | `AG` + `RS` | 每层 **$4 b s h$**（BF16 流量 $16\frac{T-1}{T}bsh$） | **最高危**：每层 4 次硬阻塞 | **严格锁死机内 NVLink**（$T \le 8$，NVL72 可扩） |
| **2** | **EP (MoE)** | `All-to-All` | 每 MoE 层 **$4 k b s h$**（随 Top-$k$ 暴涨） | **高危**：跨机 Incast，需 DualPipe 掩盖 | 优先机内；跨机必配 **Node-Limited Routing** |
| **3** | **CP** | `Ring` / `A2A` | Ring: $2 b s h_{kv}$；Ulysses: $\frac{2bs(h+h_{kv})}{P}$ | **中高**：长序列 Ring 可完美重叠 | Ulysses 机内（$\le n_{kv}$）；Ring 跨机同 Rail |
| **4** | **DP/FSDP** | `RS` + `AG` | 每 **Step** $2\Psi$（ZeRO-1）或 $3m\Psi$（ZeRO-3） | **极佳**：整段反向隐藏，步末仅 1 次 | 跨机同 Rail；FSDP 优选 **HSDP**（机内分片） |
| **5** | **PP** | `P2P` | 仅 Stage 边界 **$2 b (s/T) h$** /微批 | **带宽最省**：矛盾在气泡非带宽 | **最宜跨机 / 跨 POD**，可跨高收敛比 Spine |

---

## 三、5D Rank Mesh 排布秩序与双网格解耦

总卡数 $W = \text{TP} \times \text{CP} \times \text{DP} \times \text{PP}$。Megatron-Core 默认按从内到外 **`tp-cp-ep-dp-pp`** 分配连续物理 Rank：

```text
global_rank 步长（由内到外递增，通信越密越靠内）：
  Stride 1             : TP  → 连续 8 卡落同一台机器 NVSwitch
  Stride TP            : CP  → 相邻节点同号 GPU 落同一 Leaf Rail
  Stride TP × CP       : DP  → 同 Rail 跨机高速 Ring/Tree
  Stride TP × CP × DP  : PP  → 最外层跨 POD（P2P 流量最小）
```

- **何时切换 `tp-cp-pp-dp`？** 在 Interleaved 1F1B（$v=4$）或 DualPipe 下，PP P2P 频率增 $v$ 倍，而每步几十个微批累积后 DP 仅末尾同步 1 次；此时把 PP 放在同 Leaf 内降低尾延迟，把最抗抖动的 DP 放最外层跨 Spine。
- **MoE 双网格解耦**：同一批卡在 Attention 层看作 `TP × CP × DP × PP`，在 MoE 层切为 `ETP × EP × EDP × PP`（满足 $\text{TP}\cdot\text{CP}\cdot\text{DP} = \text{ETP}\cdot\text{EP}\cdot\text{EDP}$）。常用 Attention `TP=4, CP=2` + MoE `ETP=1, EP=8`，把宝贵的机内 NVLink 全留给 EP All-to-All！

---

## 四、显存预算硬账本（选型前置约束）

以 H100 80GB（安全红线 **~70 GB**）为例，BF16 + FP32 AdamW + Distributed Optimizer (ZeRO-1)：
1. **静态显存**（单卡参数 $\Psi_{\text{local}} = \frac{\Psi}{\text{TP}\cdot\text{PP}}$）：
   $$M_{\text{static}} = \underbrace{(2 + 4)\,\Psi_{\text{local}}}_{\text{BF16 权重 + FP32 梯度桶}} + \underbrace{\frac{12}{\text{DP} \cdot \text{CP}}\,\Psi_{\text{local}}}_{\text{分片主权重 + Adam } m,v}$$
2. **动态激活显存**（开启 TP+SP+FlashAttn+选择性重计算后单层约 $12\frac{bsh}{\text{TP}\cdot\text{CP}}$ Bytes）：
   $$M_{\text{act, peak}} \approx \text{PP} \times \frac{L}{\text{PP}} \times M_{\text{act, layer}} = L \cdot M_{\text{act, layer}}$$
   > **铁律提醒**：1F1B 下 Stage 0 峰值激活中的 $\text{PP}$ 分子分母**抵消**——增大 PP 只能减静态显存，**无法降 Stage 0 峰值激活**！降激活必须靠 SP、CP、`MBS=1` 或激活重计算。

---

## 五、端到端选型五步法与三大集群实战配方

硬约束：$\text{GBS}_{\text{tokens}} = \text{MBS} \times S \times \text{DP} \times m \implies m = \frac{\text{GBS}_{\text{tokens}}}{\text{MBS} \cdot S \cdot \text{DP}}$。

**五步配方**：① **定静态**（TP 先塞机内且 $\le n_{kv}$，装不下再加 PP/FSDP）→ ② **定长文**（$S \ge 32\text{K}$ 加 CP 把 $S/\text{CP}$ 压回 4K–16K）→ ③ **定气泡**（确保 $m \ge 4\cdot\text{PP}$ 或开 Interleaved $v=2\sim 4$）→ ④ **定激活**（`MBS=1` + SP + FlashAttn + Selective Recompute，仍爆再局部 Full）→ ⑤ **定均衡**（首尾 PP 减 1~2 层均衡 LM Head，校验 Rail 对齐）。

### 配方 1：7B Dense（$L=32, h=4096, S=8\text{K}$）@ 64× H100（8 机）
- 7B 全状态仅 112 GB，机内 8 卡 FSDP/ZeRO-1 即压至 $<15\text{ GB}$/卡。开 TP 反而切碎 4096 隐藏维并引入层内阻塞通信。
- **最优配置**：**`TP=1, CP=1, PP=1, DP=64`（HSDP 或 ZeRO-1）**，`MBS=2`, `GBS=4M`（$m=4$）。若扩至 128K 长文，切换 **`TP=1, CP=8 (机内), PP=1, DP=8`**。

### 配方 2：70B Dense（$L=80, h=8192, n_{kv}=8, S=8\text{K}$）@ 512× H100（64 机）
- 静态权重+梯度达 420 GB；先取机内 **`TP=8`（+SP）** 降至 52.5 GB → 叠加跨机 **`PP=4`（Interleaved $v=2$，首尾减层）** 降至 13.1 GB → 剩余 **`DP=16`**（优化器仅 ~6.5 GB）。
- 设 `MBS=1, GBS=4M tokens`：微批数 $m = \frac{4\text{M}}{1\times 8\text{K}\times 16} = 32$，气泡率 $B = \frac{4-1}{2\times 32 + 3} = \mathbf{4.5\%}$，实测 MFU **50%–55%**！
- 若训 128K 长文：改为 **`TP=8(SP), CP=4, PP=4(v=2), DP=4`**。

### 配方 3：671B MoE（DeepSeek-V3：$L=61, E=256, k=8$, MLA）@ 2048× H800（256 机）
- **反常识神操作：`TP=1`！** 细粒度专家窄且 MLA 极省显存，弃用 TP 避免切碎 GEMM 与层内阻塞，将整台机器 8 卡 NVLink 全部让给 EP All-to-All！
- **实装配置**：**`TP=1, PP=16 (DualPipe), EP=64 (跨 8 机 + 限节点路由 M=4), DP=128 (MoE 侧 EDP=2)`** + FP8 细粒度量化 + 无辅助损失均衡，以 DualPipe 双向流水将跨机 All-to-All 近乎 100% 掩盖！

| 模型规模 | 集群规模 | 推荐 `(TP, CP, EP, PP, DP)` | 核心架构杀招 |
| :--- | :---: | :--- | :--- |
| **7B Dense (8K)** | 64× H100 | `(1, 1, 1, 1, 64)` | 纯 HSDP / ZeRO-1，零模型并行损耗 |
| **70B Dense (8K)** | 512× H100 | `(8+SP, 1, 1, 4[v=2], 16)` | 机内 NVLink 跑 TP，跨机 Rail 跑 PP/DP |
| **70B Dense (128K)** | 512× H100 | `(8+SP, 4, 1, 4[v=2], 4)` | 跨机 ZigZag Ring CP 攻克长序列墙 |
| **671B MoE (4K)** | 2048× H800 | `(1, 1, 64, 16, 128[EDP=2])` | 弃 TP 保 EP + DualPipe + 限节点路由 |

---

## 六、高频面试追问（Interview Follow-ups）

1. **Q：70B 训练选 `FSDP2` 还是 `Megatron 3D`？**  
   A：中小集群（32–128 卡）追求敏捷迭代选 `TP=8 + FSDP2`（或 HSDP）；512–16384 卡超大规模下，纯 FSDP 跨机高频 AllGather 难以被小微批掩盖，Megatron 3D（PP 低频跨机 + ZeRO-1 仅步末同步一次）扩展效率完胜。
2. **Q：纯 PCIe 集群（无 NVSwitch）怎么改配比？**  
   A：坚决砍掉高 TP（`TP=1` 或同 Switch 下 `TP=2`），改用更高 **PP**（极低点对点流量）+ **ZeRO-1 / FSDP** + 积极重计算。
3. **Q：集群从 512 卡扩至 4096 卡，但 GBS 撞到 $B_{\text{crit}}$ 上限不能再放大，多出的卡怎么吃掉？**  
   A：DP 不能再扩（否则 $m < \text{PP}$ 气泡炸裂），应把新增 GPU 投入**不增加 GBS 的维度**：① 增 **CP** 切序列；② 开 **ZeroBubble / Interleaved** 压高 PP 气泡；③ 在 NVL72 域扩 **TP** 或 MoE 扩 **EP**。
