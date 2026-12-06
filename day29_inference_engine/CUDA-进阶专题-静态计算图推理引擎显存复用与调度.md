# CUDA 进阶专题：静态计算图推理引擎显存复用与调度

> 本专题是 [Day 29 README](./README.md) 的推理系统底层架构延伸。基础 Linear+ReLU 融合与 Softmax 串联请直接参阅主教程；下文深入 TensorRT / ONNX Runtime / TVM 等工业级静态图推理引擎的核心底座：DAG 拓扑排序策略、Tensor 生命周期区间分析、**静态显存规划器（Static Memory Planner）** 的区间装箱算法，以及算子 Workspace 复用。
>
> **关联天数**：[Day 24 TensorRT 概念](../day24_tensorrt/README.md) · [Day 34 GPU 显存分配器](../day34_memory_pool/CUDA-专题-CUDA显存分配器内幕与碎片治理.md) · [Day 92 CUDA Graph](../day92_cuda_graph/README.md)

---

## 1. 静态图 IR 与拓扑调度：顺序不同，显存峰值差一倍

深度学习推理模型在编译期被解析为有向无环图（DAG），节点为算子（Op），边为张量（Tensor）。**静态图的终极红利在于“全局上帝视角”**：在真正执行推理前，所有张量的 Shape、依赖关系和存活时间全部已知，引擎可以离线算出全局最优的执行序列与显存布局。

### 拓扑序对峰值工作集（Peak Working Set）的剧烈影响
同一个包含多分支（如 ResNet Residual / Inception / U-Net Skip Connection）的 DAG，往往存在大量合法的 Kahn 拓扑排序，但不同顺序对应的**同时存活张量总和**大相径庭：

```text
           ┌──► [Op B: 产生 T2 (16MB)] ──► [Op D: 产生 T4 (4MB)] ──┐
[Op A: T1]─┤                                                        ├──► [Op F: Concat]
           └──► [Op C: 产生 T3 (16MB)] ──► [Op E: 产生 T5 (4MB)] ──┘
```

- **BFS 风格调度（A → B → C → D → E → F）**：执行完 B 和 C 时，`T2 (16MB)` 与 `T3 (16MB)` **同时存活**，峰值显存高达 **32 MB+**。
- **DFS 优先消解分支（A → B → D → C → E → F）**：先跑完左侧支路把 `T2 (16MB)` 压缩为 `T4 (4MB)` 并立即释放 `T2`，再跑右侧 `T3 (16MB)`，峰值显存仅为 `4 + 16 = 20 MB`（直接立省近 40%！）。

> **工业界调度启发式**：优先调度**能立即释放大体积上游输入张量**、且**输出体积更小**的就绪节点（类似编译原理中的 Sethi-Ullman 最小寄存器调度思想）。

---

## 2. Tensor 生命周期分析（Liveness Interval Analysis）

确定算子线性执行序列 $O_0, O_1, \dots, O_{K-1}$ 后，推理引擎将所有张量分为三类管理：
1. **常驻持久区（Persistent）**：模型权重、图输入/输出张量（生命周期贯穿整个推理会话）。
2. **中间激活区（Activations）**：只在图中短暂产生并被后续算子消费——**静态复用优化的主战场**。
3. **算子临时工作区（Workspace）**：cuBLASLt / cuDNN 卷积算法所需的 scratchpad，**仅在单个算子 $O_t$ 执行瞬间存活**（区间 $[t, t]$）。

对于每个中间激活张量 $v$，精确计算其生命周期闭区间 $[t_{\text{birth}}(v), t_{\text{death}}(v)]$：
- $t_{\text{birth}}(v)$：生产该张量的算子索引。
- $t_{\text{death}}(v) = \max \{ t \mid O_t \text{ 消费了 } v \}$：**最后一个**读取它的算子索引。
- **重要边界**：当 $O_t$ 正在执行时，其输入张量（即便 $t = t_{\text{death}}$）与输出张量（$t = t_{\text{birth}}$）**同时存活**，因此除非满足严格 In-place 条件，否则区间端点重合 $[a, t]$ 与 $[t, b]$ **不可复用同一显存**！

---

## 3. Static Memory Planner：将峰值显存压低 3~5 倍

静态显存规划的数学本质是 **动态存储分配问题（Dynamic Storage Allocation, DSA）**——等价于二维时间-空间矩形无重叠装箱（NP-Hard）：每个张量 $v$ 是一个宽为 $(t_{\text{death}} - t_{\text{birth}})$、高为 $\text{align}_{256}(\text{size}(v))$ 的矩形，要求为每个张量分配一个单一连续大 Arena 缓冲内的偏移 `offset[v]`，使得任意生命周期相交的两个张量在地址空间互不重叠，且最大上界 $\max_v(\text{offset}[v] + \text{size}(v))$ 最小。

### 3.1 工业界最经典高效算法：Greedy-by-Size-Offset（TFLite / TVM / TRT 核心策略）

按张量**字节大小降序排列**（优先安置“大块头”，用小张量填补缝隙），对每个张量寻找与所有已分配且生命周期相交张量不冲突的**最低可用地址偏移**：

```cpp
struct TensorAlloc {
    int id;
    size_t size;          // 已按 256 Bytes 向上对齐
    int birth, death;     // 闭区间 [birth, death]
    size_t offset = 0;    // 规划结果：在统一 Arena 中的字节偏移
};

// 静态显存规划：返回统一 Arena 所需的总峰值字节数
size_t plan_static_memory(std::vector<TensorAlloc>& tensors) {
    // 1. 按体积降序排列（同体积按存活时间长者优先）
    std::sort(tensors.begin(), tensors.end(), [](const auto& a, const auto& b) {
        return a.size != b.size ? a.size > b.size : (a.death - a.birth) > (b.death - b.birth);
    });

    std::vector<TensorAlloc*> placed;
    size_t peak_arena_bytes = 0;

    for (auto& cur : tensors) {
        // 2. 收集所有与 cur 生命周期相交的已放置张量，并按 offset 升序排列
        std::vector<std::pair<size_t, size_t>> busy_ranges;
        for (auto* p : placed) {
            if (!(p->death < cur.birth || p->birth > cur.death)) {
                busy_ranges.emplace_back(p->offset, p->offset + p->size);
            }
        }
        std::sort(busy_ranges.begin(), busy_ranges.end());

        // 3. 首次适应（First-Fit）寻找最低合法间隙
        size_t candidate = 0;
        for (const auto& [start, end] : busy_ranges) {
            if (candidate + cur.size <= start) break; // 找到足够大的空隙！
            candidate = std::max(candidate, end);
        }
        cur.offset = candidate;
        peak_arena_bytes = std::max(peak_arena_bytes, cur.offset + cur.size);
        placed.push_back(&cur);
    }
    return peak_arena_bytes;
}
```

### 3.2 Time × Offset 显存复用甘特图直观演示

假设某 6 层网络各层激活体积合计 **44 MB**，经过上述规划器排布后，全部折叠进一块 **16 MB 的单一 Arena**（节省 **2.75×**；深层 ResNet-50 / ViT 通常可压缩 **4~6×**）：

```text
Offset (MB)
 16 ┤                                 ┌──────┐
    │                                 │T4(4M)│
 12 ┤         ┌────────────┐          └──────┴──────┐
    │         │  T2 (8MB)  │          ┌──────┐T5(4M)│
  8 ┤┌────────┤  (含跳过边) │          │T3(4M)├──────┤
    ││ T0(8M) ├────────────┴───┐      └──────┘      │
  4 ┤│        │    T1 (8MB)    │      ┌─────────────┤
    ││        │                │      │   T6 (8MB)  │
  0 ┼┴────────┴────────────────┴──────┴─────────────┴──► 执行时间步 t
    t=0      t=1      t=2     t=3    t=4     t=5   t=6
    (注: t=3~4 空闲区还可被 cuDNN Conv 的临时 Workspace 复用!)
```

运行时引擎只需启动时执行**唯一一次 `cudaMalloc(&arena, peak_arena_bytes)`**，所有算子输入/输出指针在编译期直接固化为 `arena + offset[v]`，推理热路径上实现 **0 次 `cudaMalloc`、0 显存碎片**！

---

## 4. 进阶优化：In-place、Workspace 共享与多流安全

### 4.1 In-place（原地执行）与 View/Zero-Copy 的严格前置条件
对于逐元素算子（ReLU / SiLU / GeLU / Dropout / Residual Add），让输出直接覆盖输入地址（`offset[out] == offset[in]`）可再省一层激活显存，但编译器必须严格校验以下三条铁律：
1. 输入张量 `in` 的**消费计数为 1**（即当前算子是 `in` 的唯一且最后一个读者，没有 Residual 旁路还等着读它）；
2. `in` 不是只读权重或外部用户传入的图输入张量（防止悄悄篡改调用方原始数据）；
3. `sizeof(out) <= sizeof(in)` 且数据类型与内存步长（Stride）兼容。

### 4.2 算子 Workspace 与激活 Arena 的“错峰共享”
像 `cublasLtMatmul` 或 Winograd 卷积常需要几十 MB 的临时 Workspace。初学者往往单独 `cudaMalloc` 一块独立的 Workspace Buffer，造成双份浪费。
**高阶做法**：把每个算子 $O_t$ 的 Workspace 也视作一个生命周期严格为 $[t, t]$ 的虚拟张量，直接塞进同一个 `plan_static_memory` 规划器！当网络前后半段激活体积较小时，大 Workspace 自动复用激活低谷区的空洞，进一步压低总峰值显存。

### 4.3 与 CUDA Graph 的天生绝配
CUDA Graph 要求录制期间所有 Kernel 的设备指针地址**在重放期间保持绝对恒定**。静态显存规划器的固定 `arena + offset[v]` 布局天然满足这一硬约束：一次规划 + 一次图捕获，即可把数百个 Kernel 的 CPU 发射开销从数毫秒压降至 ~5 µs（详见 [Day 92 CUDA Graph](../day92_cuda_graph/README.md)）。

---

## 5. 高频面试追问

1. **Q：静态规划器这么好，遇到动态 Shape（如 LLM 变长序列 / 动态 Batch）怎么办？**
   - **A**：工业界（如 TensorRT Optimization Profile）采用三种折中策略：① **Upper-Bound 静态规划**：在预设的 `[min_shape, opt_shape, max_shape]` 中按 `max_shape` 离线算好偏移布局，运行时小请求直接复用子切片（零分配开销，但小输入显存利用率偏低）；② **分桶多计划（Bucketing）**：为常见尺寸桶（如 `seq=128/512/2048`）缓存多套 Plan；③ **运行时轻量重规划**：Shape 变化时在 CPU 端耗时 < 0.2ms 重跑 `plan_static_memory`，按需扩展单一 Arena 缓冲（仅放大不缩小）。
2. **Q：如果推理引擎开启了多 CUDA Stream 并行执行两个独立分支（如 Inception 双分支），原有的线性 Liveness 区间还安全吗？**
   - **A**：**不安全！** 线性序列假设分支 B 在分支 A 之后执行，规划器可能把 A 释放的内存立刻复用到 B。一旦 A 和 B 在两条并发 Stream 上同时运行，就会发生致命的**数据踩踏（Memory Corruption）**！多流模式下必须改为**偏序图可达性分析**：只有当节点 $u$ 到节点 $v$ 存在明确的**同步依赖路径**（同 Stream 顺序或经由 `cudaEvent` 串行化）时，二者才能复用同一显存区域。
3. **Q：为什么 Arena 中每个张量的偏移必须按 256 Bytes（而非 4 或 16 Bytes）对齐？**
   - **A**：一方面满足 CUDA 纹理对象、Tensor Core (`wgmma`/TMA 16B~128B Swizzle) 以及 128-bit 向量化合并访存的对齐要求；另一方面，GPU L2 Cache Line 为 128 Bytes，256 Bytes 对齐与 `cudaMalloc` 原生保证一致，彻底杜绝两个相邻张量共享同一 Cache Line 引发的伪共享或越界对齐报错。
