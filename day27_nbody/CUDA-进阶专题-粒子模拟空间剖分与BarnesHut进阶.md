# CUDA 进阶专题：粒子模拟空间剖分与 Barnes-Hut 进阶

> 本专题是 [Day 27 README](./README.md) 的算法与硬件微架构延伸。基础万有引力公式、`float4` 打包及双缓冲请直接参阅主教程；下文聚焦 $O(N^2)$ Shared-Memory Tiling 的精确指令/SFU 瓶颈分析、GPU 端 $O(N\log N)$ Barnes-Hut 八叉树构建（Morton 空间填充曲线 + 并行建树）以及辛积分数值稳定性。
>
> **关联天数**：[Day 06 分块矩阵乘法](../day06_tiled_matmul/README.md) · [Day 16 并行排序](../day16_sort/README.md) · [Day 17 前缀和 Scan](../day17_scan/README.md)

---

## 1. $O(N^2)$ Shared-Memory Tiling 的算术强度与 SFU 瓶颈

基础 `nbody_kernel` 每个线程直接遍历全局数组 `d_pos[0..N-1]`，虽然借助 L1/L2 广播缓存了一部分数据，但当 $N$ 超过数万、超出 L2 容量时，访存带宽瞬间成为硬墙。

引入大小为 $P$（通常 $P = \text{blockDim.x} = 256$）的 Shared Memory Tile 后，Block 内 $P$ 个线程协作加载 $P$ 个 `float4`（共 $16P$ 字节）进 `__shared__ float4 shPos[P]`，随后所有线程复用这 $P$ 个粒子完成 $P^2$ 次成对引力计算：

| 指标 | 直接遍历 Global（冷缓存最坏情况） | Shared-Memory Tiling ($P=256$) | 优化倍率 |
| :--- | :---: | :---: | :---: |
| 每步全局内存读取量 | $16 N^2$ Bytes | $16 N^2 / P$ Bytes | **$256\times$** |
| 每次相互作用计算量 | ~20 FLOPs（含 1 次 `rsqrtf`） | ~20 FLOPs | $1\times$ |
| **算术强度 (AI)** | $20 / 16 = 1.25$ FLOP/B | $20 \times 256 / 16 = \mathbf{320}$ FLOP/B | **$256\times$** |

### 隐藏硬件瓶颈：为什么 Tiling 之后反而卡在 SFU（Special Function Unit）？
当算术强度跃升至 320 FLOP/B（远超现代 GPU 的 FP32 Roofline 拐点 ~20~60 FLOP/B），Kernel 彻底转为 **Compute-Bound**。但此时真正的瓶颈往往不是普通 FP32 FMA 单元，而是 **`rsqrtf()` 所占用的 SFU（特殊函数单元）**：
- 在主流微架构（Ampere / Ada / Hopper）中，每个 SM 子分区的 FP32 ALU 吞吐通常是 SFU 吞吐的 **4× ~ 8×**（例如每周期发射 1 条 32-wide FP32 FMA，却仅能每 4~8 周期发射 1 条 `MUFU.RSQ`）。
- 单次相互作用中：19 条普通 FP32 算术指令 vs 1 条 `rsqrtf`，配比刚好接近硬件极限；若不加 `#pragma unroll 8` 展开内层循环，指令级并行（ILP）不足会导致 Warp 频繁停顿在 `Short Scoreboard`（等待 `MUFU.RSQ` 返回结果）。
- **进阶加速技巧**：利用单精度硬件 `rsqrtf` 后不再做牛顿迭代（相对误差 $2^{-22}$ 对 N-Body 足够），或用 **Multi-body per Thread（单线程同时更新 2~4 个粒子）** 将 Shared Memory 广播读取开销再摊薄 2~4 倍，同时倍增 ILP。

---

## 2. 从 $O(N^2)$ 到 $O(N\log N)$：Barnes-Hut 八叉树原理

当粒子数达到百万级（$N=10^6$），即便算力拉满，$N^2 = 10^{12}$ 次相互作用也不可接受。**Barnes-Hut 算法**的核心洞察是物理多极近似：

> 将空间递归八等分为八叉树（Octree），每个内部节点存储其子树所有粒子的**总质量 $M$ 与质心 $\mathbf{c}$**。计算粒子 $i$ 受力时自顶向下遍历树：若当前节点包围盒边长 $s$ 与质心距离 $d = \|\mathbf{c} - \mathbf{r}_i\|$ 满足 **MAC（Multipole Acceptance Criterion）张角判据**：
> $$\frac{s}{d} < \theta \quad (\text{典型值 } \theta \in [0.5, 0.8])$$
> 则直接将该节点视作一个质点计算引力并**剪枝整棵子树**，截断误差为 $O((s/d)^2)$。

```text
               [Root: 全空间, M_total, CoM]
               /       |        |        \
         [Octant 0] [Octant 1] ...     [Octant 7]
          /    \                         (远处节点: s/d < θ -> 直接当质点剪枝!)
      [p1,p2] [p3]  (近处节点: s/d >= θ -> 递归展开到叶子精确计算)
```

---

## 3. GPU 端无锁建树：Morton 曲线与并行基数树

CPU 上习惯用指针递归逐个插入粒子构建八叉树，在 GPU 上会引发灾难性的锁竞争与动态内存分配。工业级 GPU 建树（Karras 2012 范式）采用**完全无锁的数据并行流水线**：

```text
[1] 归约求全局包围盒 BBox ──► [2] 计算 30-bit Morton Code ──► [3] GPU Radix Sort 按码排序
                                                                        │
[5] 自底向上归约各节点质心 ◄── [4] 并行构造内部节点拓扑 (LCP 前缀匹配) ◄───┘
```

### 3.1 30-bit Morton Code（Z-Order 空间填充曲线）
将归一化的 3D 坐标 $(x,y,z) \in [0,1)^3$ 量化为三个 10-bit 整数（$0\sim 1023$），通过位扩张将三者的比特交错排列成 30-bit 键：`z9 y9 x9 z8 y8 x8 ... z0 y0 x0`。其绝妙性质在于：**空间上邻近的粒子，排序后在内存数组和树结构上也大概率相邻**！

```cpp
// 将 10-bit 整数扩张为每 3 位占 1 位的 30-bit 掩码
__device__ __forceinline__ uint32_t expand_bits(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

__device__ __forceinline__ uint32_t morton3D(float x, float y, float z) {
    x = fminf(fmaxf(x * 1024.0f, 0.0f), 1023.0f);
    y = fminf(fmaxf(y * 1024.0f, 0.0f), 1023.0f);
    z = fminf(fmaxf(z * 1024.0f, 0.0f), 1023.0f);
    return (expand_bits((uint32_t)x) << 2) |
           (expand_bits((uint32_t)y) << 1) |
            expand_bits((uint32_t)z);
}
```

### 3.2 为什么 Morton 排序能顺带拯救 Warp 发散？
在树遍历阶段（每线程负责一个粒子，用显式栈遍历树），若线程 0~31 的粒子随机散落在星系各处，同一 Warp 内各线程对 `s/d < theta` 的判定截然不同，导致严重的 **Warp Divergence**（一个线程需要下探，全 Warp 陪跑）和随机树节点访存。
**按 Morton 顺序直接排布粒子数组并映射到相邻线程后**，同一个 Warp 内的 32 个粒子天然聚在极小的三维空间簇中，它们对远处星团的剪枝决策高度一致，分支效率与 L1 缓存命中率可提升 3~5×！

### 3.3 自底向上质心归约的 GPU 无锁同步技巧
并行建树生成 $N-1$ 个内部节点后，需要汇总子树质量与质心。若每个叶子线程直接沿父指针向上爬，两个子节点会同时到达父节点。经典做法是在每个内部节点维护一个 `int visited = 0` 原子计数器：
- 第一个到达的线程执行 `if (atomicAdd(&node->visited, 1) == 0) return;` **立即退出**；
- 第二个到达的线程看到返回值为 `1`（说明兄弟子树已算完并经 `__threadfence()` 刷出内存），安全地合并左右子节点的质量与质心，继续向祖父节点爬升！全程零锁死、零额外 Kernel 启动。

---

## 4. 软化长度与时间积分器的数值稳定性

| 数值要素 | 教学版实现 | 物理陷阱与误差分析 | 工程级改进 |
| :--- | :--- | :--- | :--- |
| **软化势能** | `dist2 = dx²+dy²+dz² + ε²` | 对应 **Plummer 势** $\Phi = -Gm/\sqrt{r^2+\epsilon^2}$；$\epsilon$ 过小会导致近距碰撞速度爆表（需要极小 $\Delta t$），过大则抹平双星动力学 | 取值与平均粒子间距成比例：$\epsilon \approx 0.01 \sim 0.05 \cdot N^{-1/3} L$ |
| **时间积分** | 显式欧拉：$v_{n+1}=v_n+a_n\Delta t,\ x_{n+1}=x_n+v_{n+1}\Delta t$ | 显式前向欧拉每步引入 $O(\Delta t^2)$ 局部截断误差，且**不守恒哈密顿量**，长时模拟系统总能量单调发散（轨道外螺旋炸开） | **Velocity Verlet / Leapfrog 辛积分**：保持相空间体积守恒，总能量仅在真值附近有界振荡 |

**Velocity Verlet 两步更新（与欧拉几乎同成本，仅多存一次旧加速度或拆成 Kick-Drift-Kick）**：
```text
半步加速 (Kick):  v_{n+1/2} = v_n + 0.5 * a_n * dt
整步漂移 (Drift): x_{n+1}   = x_n + v_{n+1/2} * dt
重算引力:         a_{n+1}   = Force(x_{n+1})
半步加速 (Kick):  v_{n+1}   = v_{n+1/2} + 0.5 * a_{n+1} * dt
```

---

## 5. 高频面试追问

1. **Q：Barnes-Hut 的 $O(N\log N)$ 什么时候反而不如 $O(N^2)$ Shared-Memory Tiling 快？**
   - **A**：当 $N$ 较小（通常 $N < 16384 \sim 32768$，取决于 GPU 算力和 $\theta$）时。$O(N^2)$ Tiling 是极度规整的密集浮点流水线，能跑出 GPU 峰值算力的 70%+；而 Barnes-Hut 需付出每步重建树（排序 + 建树 + 归约）的固定开销，且树遍历仍伴随不规则指针跳转与栈操作。只有当 $N$ 足够大时，渐近复杂度优势才能彻底压倒常数因子。
2. **Q：多粒子坐标落入同一个 30-bit Morton 单元格（重复键）时，并行基数树怎么处理？**
   - **A**：在比较两个粒子的最长公共前缀（LCP）时，若 Morton 码完全相等，将**粒子排序后的数组下标 `i` 拼接到低位作为 Tie-Breaker**，确保任意两粒子的扩展键严格唯一，树拓扑构建永不死循环。
3. **Q：如何在 N-Body Tiling Kernel 中兼顾双精度物理精度与单精度性能？**
   - **A**：大规模天体模拟常采用混合精度：粒子位置差 `dx = other.x - my.x` 在大尺度星系中易发生灾难性相消，可用 **FP64 或双 float（Double-Single）存储坐标**，求完相对位移后转 FP32 计算 `rsqrtf` 与加速度，兼顾轨道守恒与 SFU 吞吐。
