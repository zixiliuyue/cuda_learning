# CUDA 进阶专题：不规则图计算负载均衡与 Frontier 扩展

> **前置基础**：CSR 格式基础、`atomicCAS` 与逐层 Frontier BFS 教学实现见 [./README.md](./README.md)。本文聚焦真实不规则图三大核心优化：应对幂律度倾斜的 **三级协同负载均衡**、**Direction-Optimizing BFS** 切换，以及消除全局原子热点的 **Warp 聚合前沿压缩**。

---

## 1. 幂律度倾斜与三级协同边扩展（Merrill-Garland）

社交网络/网页图呈幂律分布（90% 节点度 $<10$，超级 Hub 度达 $10^6$）。1 线程 1 点（Thread-Centric）会让 1 个大度 Lane 拖死整条 Warp，且随机 CSR 访存使带宽跌破 10%。工业引擎（Gunrock / cuGraph）按度数动态分流三级协同：

| 映射层级 | 适用度数阈值 | 协作机制 | 收益 |
|---|---|---|---|
| **Thread-Centric** | $d < 32$ | 每线程独立展开邻居 | 零协作开销，小度高并发 |
| **Warp-Centric** | $32 \le d < \text{BLOCK}$ | `__ballot_sync` 选出中度节点，`__shfl_sync` 广播起止边号，32 线程合并扫邻 | 消除 Warp 内部发散，100% 合并读 |
| **CTA-Centric** | $d \ge \text{BLOCK}$ | Shared Memory 竞选，全 Block 协同扫单个超级 Hub | 彻底消灭长尾延迟 |

```cpp
// Warp-Centric 边扩展核心骨架
int lane = threadIdx.x & 31;
unsigned mask = __ballot_sync(0xffffffffu, deg >= 32);
while (mask) {
    int leader = __ffs(mask) - 1;
    mask &= (mask - 1);
    int s = __shfl_sync(0xffffffffu, edge_start, leader);
    int e = __shfl_sync(0xffffffffu, edge_end,   leader);
    for (int i = s + lane; i < e; i += 32) { /* 合并访问 csr_edges[i] */ }
}
```

> **数学绝对均衡（Merge-Path / Edge-Centric）**：对当前 Frontier 度数做前缀和（见 [Day 17](../day17_scan/README.md)）得总边数 $E_f$，每线程按全局边号二分定位所属源节点，彻底消除任意度分布的倾斜。

---

## 2. Direction-Optimizing BFS：Top-Down vs Bottom-Up（Beamer）

小世界图仅需 6~10 跳遍历全图，中段爆发层覆盖半张图时，继续 **Top-Down（Push）** 会浪费 90% 算力检查已访问邻居。切换为 **Bottom-Up（Pull）** 后，遍历所有未访问点并查其入边，**只要命中 1 个前沿父节点立即 `break`**，且 **零原子写冲突**：

```
Top-Down (Push, 稀疏前沿):             Bottom-Up (Pull, 稠密前沿):
  for u in Frontier:                     for v in Unvisited:
      for nb in out_edges(u):                for p in in_edges(v):
          if !visited[nb]:                       if p in Frontier_Bitmap:
              atomicCAS + push                       parent[v]=p; visited[v]=1; break! (命中即停!)
```

- **启发式切换**：`edges_to_check > unvisited_edges / α`（$\alpha \approx 14$）切入 Bottom-Up；`frontier_size < V / β`（$\beta \approx 24$）切回 Top-Down。
- **Bitmap 压缩**：将 `visited` 与 `frontier` 存为 1-bit 位图（3200 万节点仅 4 MB），完整常驻 L2 Cache。

---

## 3. Warp 聚合前沿压缩（Warp-Aggregated Atomics）

直接 `atomicAdd(next_size, 1)` 会让百万线程争抢单一全局地址。通过 Warp 级聚合可将全局原子数骤降 **32 倍**：

```cpp
__device__ void warp_push_frontier(bool found, int nb, int* next_q, int* next_size) {
    unsigned mask = __ballot_sync(0xffffffffu, found);
    if (!mask) return;
    int lane = threadIdx.x & 31, leader = __ffs(mask) - 1, base = 0;
    if (lane == leader) base = atomicAdd(next_size, __popc(mask)); // 每 Warp 仅 1 次全局原子加！
    base = __shfl_sync(0xffffffffu, base, leader);
    if (found) next_q[base + __popc(mask & ((1u << lane) - 1))] = nb;
}
```

---

## 4. Profiling 指标、工程坑与面试追问

- **核心指标**：行业以 **TEPS（每秒遍历边数）** 衡量（Graph500 基准，单 H100 优化版可达 100+ GTEPS）。NCU 重点盯分支一致性与全局原子扇区数。
- **高频工程坑**：① 无脑直接调 `atomicCAS` 导致已访问节点仍触发昂贵 L2 原子写回——改为 **Test-and-Test-and-Set**（先读 `if (!visited[nb])` 再 CAS）立提 2x~5x；② 有向图做 Bottom-Up 忘记存储转置后的 **CSC 入边表**；③ `visited` 用 `int` 浪费 32 倍 L2 容量。

### 面试深挖 Q&A
- **Q1：为何 Bitmap + Test-and-Test-and-Set 对大图收益巨大？**
  A：图遍历是典型随机 DRAM 访存；Bitmap 将工作集缩 32 倍装进 L2，前置只读过滤掉 90% 重复访问，避免触发全局原子锁与缓存行失效。
- **Q2：能否用单个 Persistent Kernel + `grid.sync()` 省去逐层主机同步？**
  A：小图可省每层几微秒的 Host Launch + `next_size` D2H 同步；但大图层数极少（<15 层），且 Cooperative Launch 限制活跃 Block 上限，反而可能损失并行度。
- **Q3：CSR 无法高效支持动态增删边，工业图数据库怎么解？**
  A：采用分块链表或 GPU Slab 内存池（如 Hornet/STINGER）按固定大小 Chunk 管理邻接表，兼顾动态更新与局部合并访问。

---

**关联学习**：[Day 17 前缀和与流压缩](../day17_scan/README.md) · [Day 32 cuSPARSE 稀疏矩阵](../day32_cusparse/README.md)
