# CUDA 进阶专题：GPU 光追发散治理与 Wavefront 架构

> 本专题是 [Day 28 README](./README.md) 的工业级实时渲染底层延伸。基础二维线程映射、光线-球体求交与漫反射着色请直接参阅主教程；下文剖析 GPU 路径追踪中的次级光线发散、BVH 遍历栈压力、**Wavefront Path Tracing** 架构重构以及硬件 RT Core / SER 演进。
>
> **关联天数**：[Day 27 空间剖分与树遍历](../day27_nbody/CUDA-进阶专题-粒子模拟空间剖分与BarnesHut进阶.md) · [Day 35 Nsight Warp Stall 诊断](../day35_nsight_profiling/CUDA-专题-Roofline建模与Nsight-WarpStall诊断心法.md)

---

## 1. 为什么 Megakernel 路径追踪在 GPU 上“水土不服”？

Day 28 示例中只发射了**主光线（Primary Ray）**——同一 16×16 Block 内的相邻像素方向高度一致，极易跑出高吞吐。但在真实物理渲染的**蒙特卡洛路径追踪（Path Tracing）**中，光线每次撞击表面后都会按 BRDF 分布随机弹射出**次级光线（Secondary Ray）**，连续弹射 4~8 跳。

如果沿用直觉的 **Megakernel（巨型单内核）** 写法（每个线程在一个 `for (bounce = 0; bounce < MAX_DEPTH; ++bounce)` 循环内包办求交、材质采样、阴影测试、纹理读取）：

1. **执行发散（Execution Divergence）**：第 3 跳后，一个 Warp 的 32 条光线中可能 18 条已飞向天空或被俄罗斯轮盘赌（Russian Roulette）提前终止，剩下 14 条分别击中玻璃、金属、皮肤、发光体 4 种材质——由于 SIMT 掩码执行，整个 Warp 必须**串行把 4 套材质代码全跑一遍**，有效 SIMD 利用率跌破 **15%~20%**！
2. **访存发散（Data Divergence）**：反弹后的光线飞向四面八方，同一 Warp 内 32 条线程同时请求 32 个毫不相干的 BVH 子树节点与纹理贴图块，L1/L2 缓存瞬间击穿，退化为 32 次独立 DRAM 事务。
3. **寄存器爆炸与局部内存溢出（Register Pressure & Spilling）**：Megakernel 把所有材质着色器、光源采样、BVH 遍历状态打包进同一个编译单元，寄存器需求常飙升至 **128~255 个/线程**，导致 SM Occupancy 暴跌且大量变量溢出到 Local Memory（实际落盘至 DRAM）。

---

## 2. BVH 遍历栈压力与压缩宽树优化

百万级三角形场景必须靠 **BVH（Bounding Volume Hierarchy）** 把求交复杂度从 $O(N)$ 降到 $O(\log N)$。GPU 上不能用递归（栈溢且调用开销极大），必须用显式遍历栈：

### 2.1 每线程私有栈的 Local Memory 灾难
```cpp
int stack[64]; // 若索引动态变化，编译器无法放进寄存器，直接分配到 Local Memory!
```
每个线程 256 Bytes 私有栈，乘以每 SM 1536 个并发线程 ≈ 384 KB，远超 L1 容量，导致每次 `push/pop` 都在污染 L1/L2 甚至往返显存。

### 2.2 工业级三大减压手段
- **Shared Memory Short-Stack + Stackless Restart Trail**：只在寄存器或 Shared Memory 中维护一个极浅的栈（如仅 8 层），极少数深分支溢栈时，利用 64-bit **Restart Trail 位掩码**记录走过的左右路径，从根节点低成本重启，彻底消灭 Local Memory 访问。
- **宽分支压缩树（CWBVH / BVH8）**：传统二叉 BVH2 每走一层就要读一次节点并压栈；NVIDIA 提出的 **CWBVH（Compressed Wide BVH）** 将 8 个子节点包围盒相对父包围盒量化为 8-bit 局部坐标，整个 8 叉节点压缩进 **80 Bytes（接近 1~2 个 Cache Line）**，深度减为 $\log_8 N$，访存次数与栈深度双双腰斩。
- **近优先遍历（Closest-First Ordering）**：每次相交测试返回左右子包围盒的距离 `t_near`，总是将**远节点压栈、近节点直接继续迭代**，大幅提高早剪枝（Early Rejection：`t_near > closest_t`）概率。

---

## 3. 核心破局：Wavefront Path Tracing 架构

为彻底根治 Megakernel 的发散与寄存器爆炸，Laine et al. (2013) 提出 **Wavefront Path Tracing**（也是现代 GPU 离线/实时渲染器如 PBRT-v4、Cycles X 的核心骨架）：**按渲染阶段拆分微内核 + 队列紧缩（Compaction）+ 材质分桶（Sorting）**。

```text
                       Wavefront Path Tracing 单次弹射流水线
 ┌──────────┐   Ray Queue   ┌─────────────┐   Hit Queue   ┌──────────────────┐
 │  RayGen  ├──────────────►│  Intersect  ├──────────────►│ Compaction & Sort│
 │ (生成光线)│   (SoA 布局)   │ (纯BVH/RT)  │               │ 剔除Miss/按材质分桶│
 └──────────┘               └─────────────┘               └────────┬─────────┘
       ▲                                                           │
       │                                      ┌────────────────────┼────────────────────┐
       │                                      ▼                    ▼                    ▼
       │                              ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
       │                              │ Shade: Matte │     │ Shade: Metal │     │ Shade: Glass │
       │                              │  (独立轻量内核)│     │  (独立轻量内核)│     │  (独立轻量内核)│
       │                              └──────┬───────┘     └──────┬───────┘     └──────┬───────┘
       │        Next-Bounce Ray Queue        │                    │                    │
       └─────────────────────────────────────┴────────────────────┴────────────────────┘
```

### 关键数据结构设计：SoA 队列 + 原子追加
Wavefront 将光线状态存储为 **SoA（Structure of Arrays）** 以确保全合并访存，每个材质拥有独立的轻量级 `Shade` Kernel（寄存器消耗从 180 降至 ~48，Occupancy 翻倍）：

```cpp
struct RayQueueSoA {
    float3* origin;       // 合并读取
    float3* dir;
    float3* throughput;   // 路径累计衰减权重 (beta)
    int*    pixel_idx;    // 最终贡献写回哪个像素
    int*    count;        // 全局原子计数器（当前队列有效光线数）
};

// 阶段间队列紧缩入队（Warp 级聚合原子，避免 32 线程打爆同一地址）
__device__ __forceinline__ int push_ray_warp_aggregated(int* global_count, bool active) {
    unsigned mask = __activemask();
    unsigned active_mask = __ballot_sync(mask, active);
    int lane_id = threadIdx.x & 31;
    int leader  = __ffs(active_mask) - 1;
    int base    = 0;
    if (lane_id == leader) {
        base = atomicAdd(global_count, __popc(active_mask));
    }
    base = __shfl_sync(active_mask, base, leader);
    // 计算当前活跃线程在 Warp 内的紧凑偏移
    int offset = __popc(active_mask & ((1u << lane_id) - 1));
    return base + offset;
}
```

### Megakernel vs Wavefront 权衡对比

| 维度 | Megakernel | Wavefront Path Tracing |
| :--- | :--- | :--- |
| **Warp 有效利用率** | 第 2 跳后急剧跌至 15%~30% | 经紧缩与按材质分桶后保持 **80%~95%** |
| **寄存器压力与 Spill** | 极高（所有 Shader 并集） | 低（各阶段独立编译、轻量） |
| **全局显存流量** | 低（路径状态常驻寄存器） | **上升**（队列中间状态需每跳写回/读出显存） |
| **适用场景** | 材质极简、几何简单的轻量光追 | 复杂多材质场景、工业级离线/实时路径追踪 |

> **深度洞察**：Wavefront 并非免费午餐——它用**显存队列带宽**换取了**SM 计算相干性与高 Occupancy**。因此队列布局必须精简（如将方向压缩为八面体 32-bit 编码、颜色用 `half3`），否则队列读写本身会成为新的 `Memory Bound` 瓶颈。

---

## 4. 硬件级终极武器：RT Core 演进与硬件 SER

软件层优化再极致，在 SM 的通用 FP32 单元上跑光线-包围盒（6 次比较+乘加）和光线-三角形（Möller–Trumbore 算法）仍极度消耗指令发射口。NVIDIA 自 Turing 起引入了专用 **RT Core** 硬件固定管线：

| 架构代际 | RT Core 代数 | 核心硬件突破 |
| :--- | :---: | :--- |
| **Turing (`sm_75`)** | 1st Gen | 首次卸载整个 BVH 遍历循环与 Ray-Triangle 求交，SM 只需发一条指令即可切走调度其他 Warp |
| **Ampere (`sm_80`/`86`)** | 2nd Gen | 硬件运动模糊（Motion Blur BVH 插值），求交吞吐翻倍 |
| **Ada Lovelace (`sm_89`)** | 3rd Gen | **OMM**（Opacity Micromap，树叶/铁丝网镂空免回退 SM）、**DMM**（微网格位移）、以及 **SER（Shader Execution Reordering）** |
| **Blackwell (`sm_120`)** | 4th Gen | **Linear-Swept Spheres (LSS)**（毛发几何硬件求交）、Mega-Geometry 百万动态聚类加速 |

### 什么是 SER（Shader Execution Reordering）？
Wavefront 架构最大的缺点是需要手动写队列、拆内核并承担显存读写开销。Ada 架构引入的 **SER** 本质上是**硬件辅助的动态 Warp 重组**：开发者在单个 RayGen/ClosestHit Shader 中插入一个 hint（如按命中材质 ID + 空间位置生成排序键），硬件调度器在片上直接将不同 Warp 里发散但命中相同材质的线程**重新凑成紧凑的新 Warp**，在不写回全局显存的前提下，让 Megakernel 也能享受到接近 Wavefront 的执行相干性！

---

## 5. Profiling 诊断指标与高频面试追问

在 Nsight Compute (`ncu`) 中剖析光追 Kernel，重点盯紧三个核心指标：
- **`smsp__thread_inst_executed_per_inst_executed.ratio`**（平均每条指令的活跃线程数，满分 32）：若低于 16，说明控制流发散极度严重，应立即引入队列紧缩或材质分桶。
- **`l1tex__t_sectors_pipe_lsu_mem_local_op_ld/st`**：非零且占比高，说明 BVH 栈或大结构体已溢出至 Local Memory。
- **`smsp__sass_average_branch_targets_threads_uniform.pct`**：衡量分支一致性，对比按像素遍历与按方向/空间排序后的收益。

### 高频面试追问
1. **Q：在 GPU 路径追踪中，除了按材质分桶，还有什么办法提升次级光线的 BVH 遍历缓存命中率？**
   - **A**：**Ray Sorting（光线相干性排序）**：把光线起点（量化 3D 网格）与方向（八面体 2D 映射）拼成 32-bit/64-bit 键（如 5D Morton 码），调用 GPU Radix Sort 重排光线队列，让起点相近、方向一致的光线进入同一个 Warp，大幅提高 BVH 节点的 L1/L2 共享命中率。
2. **Q：为什么工业级 GPU 光追（OptiX / Vulkan Ray Tracing）要求将 BVH 构造成只读静态结构，动态物体如何处理？**
   - **A**：采用**两级加速结构（TLAS + BLAS）**：每个刚体模型构建独立的底层 **BLAS**（Bottom-Level AS），场景只维护一个轻量顶层 **TLAS**（Top-Level AS）存放各实例的变换矩阵。物体移动时无需重建三角形级 BVH，仅更新 TLAS 并在微秒级完成 Refit；形变网格则采用树拓扑不变、仅自底向上重算包围盒的 **BVH Refit**。
3. **Q：RT Core 工作时，SM 在干什么？为什么说它提升了异构并发度？**
   - **A**：RT Core 是独立于 SM 计算核心的硬件单元。当一个 Warp 调用 `optixTrace` 进入 RT Core 执行 BVH 遍历与求交时，SM 的 Warp Scheduler 可以无缝切换去执行其他处于 Shading/降噪/光栅化阶段的 Warp，实现遍历与着色的硬件级并行重叠。
