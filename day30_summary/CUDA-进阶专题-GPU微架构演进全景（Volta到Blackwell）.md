# CUDA 进阶专题：GPU 微架构演进全景（Volta 到 Blackwell）

> 本专题是 [Day 30 README](./README.md) 的硬件体系结构总结与进阶衔接。30 天知识点回顾与 FMA 带宽测试请直接参阅主教程；下文站在十年微架构演进的宏观视角，系统拆解从 **Volta (`sm_70`) 到 Blackwell (`sm_100`/`sm_120`)** 的四大硬件代际跃迁，并给出编写“面向未来”可移植 CUDA 代码的工程准则。
>
> **关联天数**：[Day 05 设备查询](../day05_device_query/README.md) · [Day 31 FlashAttention 全景](../day31_flash_attention/CUDA-专题-FlashAttention演进全景（v1到v3与数学推导）.md) · [Day 91 Tensor Core WMMA](../day91_tensor_core_wmma/README.md)

---

## 1. 六代 NVIDIA GPU 微架构核心特性全景表

过去十年，NVIDIA GPU 的底层设计哲学完成了从**“以 SIMT 线程为核心的通用加速器”**向**“以异步张量流水线为核心的 AI 矩阵超算”**的深刻转型：

| 维度 | Volta (`sm_70`) | Turing (`sm_75`) | Ampere (`sm_80`/`86`) | Ada (`sm_89`) | Hopper (`sm_90`/`90a`) | Blackwell (`sm_100`/`120`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **代表 GPU** | V100 | T4 / RTX 2080 Ti | A100 / RTX 3090 | L40S / RTX 4090 | H100 / H200 | B200 / GB200 / RTX 5090 |
| **执行模型突破** | **独立线程调度 (ITS)** | 统一 L1/SMEM | 异步屏障硬件加速 | SER 光追重排 | **Thread Block Clusters** + DSMEM | 2-CTA 协同 MMA（`sm_100`） |
| **Tensor Core 代际** | 1st Gen (`wmma`) | 2nd Gen (`mma.sync` INT8/INT4) | 3rd Gen (TF32/BF16/2:4 稀疏) | 4th Gen (+FP8, 无 wgmma) | 4th Gen (**`wgmma`** Warpgroup 异步) | 5th Gen (**`tcgen05`** + FP4/MXFP) |
| **数据搬运原语** | Global→Reg→SMEM | 同左 | **`cp.async`** (绕过寄存器直达 SMEM) | `cp.async` | **TMA** (硬件多维异步张量引擎) | TMA 增强 + 组播直达 **TMEM** |
| **每 SM 最大 SMEM** | 96 KB | 64 KB | 164 KB (`sm_80`) / 100 KB (`sm_86`) | 100 KB | **228 KB** | 228 KB SMEM + **256 KB TMEM** (`sm_100`) |
| **核心低精度支持** | FP16 | FP16 / INT8 / INT4 | + TF32 / BF16 / FP64 TC | + FP8 (E4M3/E5M2) | + FP8 + Transformer Engine | **+ FP4 / FP6 / MXFP8 / MXFP4** |
| **片间高速互连** | NVLink 2 (300 GB/s) | NVLink 2 | NVLink 3 (600 GB/s) | PCIe Gen4 | NVLink 4 (900 GB/s) | NVLink 5 (**1.8 TB/s**) + NV-HBI |

> **关键认知**：从 `sm_80` 起，每一代性能暴涨的核心不再只是“堆更多 CUDA Core 或拉高频率”，而是**不断缩短“数据从 HBM 流入矩阵乘法器”的路径并降低指令发射与寄存器压力**。

---

## 2. 四条驱动现代 CUDA 编程范式重构的演进主线

### 主线一：执行模型跃迁——从隐式锁步到 Cluster 跨 SM 协同
1. **Volta 独立线程调度（ITS, Independent Thread Scheduling）**：
   - Pascal 及之前，一个 Warp 内的 32 个线程共享唯一程序计数器（PC），工程师常滥用“隐式 Warp 锁步”而不加同步。
   - Volta 起，每个线程拥有独立的 PC 和调用栈，允许发散分支细粒度交错执行甚至死锁修复。但也彻底终结了隐式锁步假设——**所有 Warp 级洗牌与投票必须使用带掩码的 `__shfl_sync` / `__syncwarp(mask)`**。
2. **Hopper 线程块簇（Thread Block Clusters）与 DSMEM**：
   - 传统 CUDA 层次为 `Thread -> Warp -> Block -> Grid`，不同 Block 只能借道慢速全局显存（L2/HBM）通信。
   - Hopper 在 Block 与 Grid 之间插入了 **Cluster** 层级（最多 16 个 Block 协同调度到同一 GPC 内的相邻 SM），通过 **Distributed Shared Memory (DSMEM)** 让一个 SM 的线程直接读写同 Cluster 内另一 SM 的 Shared Memory，配合 **TMA Multicast（硬件组播）**，一份矩阵 Tile 从 HBM 只读一次即可同时广播到多个 SM，L2 带宽压力骤降！

### 主线二：数据搬运革命——从寄存器搬砖到硬件 TMA
```text
[Volta/Turing]  Global Mem ──(LDG)──► Registers (占寄存器+占指令) ──(STS)──► Shared Mem
                                                                                (易触发 Spill)

[Ampere sm_80]  Global Mem ────────(cp.async 绕过寄存器)──────────────────► Shared Mem
                                      (但仍需 Warp 内每个线程算地址、发指令)

[Hopper sm_90+] Global Mem ══(单线程发 1 条 TMA 描述符, 硬件自动处理越界/Swizzle)══► Shared Mem
                                      (其余线程彻底解放, 专职 Warp Specialization 计算!)
```

- **Ampere `cp.async`**：首次允许数据绕过寄存器直接异步写入 SMEM，并配合 `cp.async.commit_group` / `wait_group` 构建多阶段（Multi-stage）软件流水线（如 CUTLASS 2.x 的 3~4 级流水线）。
- **Hopper TMA（Tensor Memory Accelerator）**：本质是嵌入在每个 SM 旁的专用多维 DMA 协处理器。只需 **1 个线程发射 1 条指令**，硬件就能根据预构建的 `CUtensorMap`（描述多维张量步长、Tile 尺寸、Swizzle 模式）自动完成整个 2D/3D/5D Tile 的异步搬运、边界补零与无 Bank Conflict 排列，并通过异步硬件屏障 **`mbarrier`** 通知消费者。这直接催生了 FlashAttention-3 的 **Warp Specialization（生产者/消费者 Warp 分工）** 范式。

### 主线三：矩阵引擎与存算解耦——TMEM 终结寄存器墙
| 阶段 | 指令粒度 | 协同规模 | 核心微架构特征 |
| :--- | :--- | :---: | :--- |
| **Volta / Ampere** | `wmma` / `mma.sync` | 1 Warp (32 线程) | 同步指令，输入和累加器**全占通用寄存器**；Tile 越大，寄存器压力越爆 |
| **Hopper (`sm_90a`)** | `wgmma.mma_async` | 1 Warpgroup (128 线程) | **异步执行**；矩阵 A/B 可直接从 SMEM 喂给 Tensor Core，不经寄存器，极大提高算术密度 |
| **Blackwell (`sm_100`)** | `tcgen05.mma` | **1 个线程发射**（可跨 2-CTA！） | 引入每 SM 专属的 **256 KB TMEM（Tensor Memory）** 存放累加器，彻底释放通用寄存器！ |

> **为什么 Blackwell 的 TMEM 是划时代变化？**
> 在 Hopper 上写极速 GEMM 或 FlashAttention-3 时，程序员最痛苦的瓶颈就是 **64K 通用寄存器不够分**（累加器动辄吃掉每线程 160+ 寄存器，不得不把 Producer Warp 降到 24~40 寄存器 via `setmaxnreg`）。Blackwell 把矩阵累加器剥离进独立的片上 **TMEM**，并允许 1 条单线程指令驱动横跨 2 个 SM 的超大 `256×256` MMA，使 SM 通用寄存器与 Tensor Core 彻底解耦。

### 主线四：数据中心版 vs 消费级同代分化（极易踩坑！）
很多开发者以为“架构代号相近就特性完全一致”，实际 NVIDIA 对数据中心芯片与消费级/工作站芯片做了精准的功能与规格切割：
- **`sm_80` (A100) vs `sm_86` (RTX 3090)**：A100 每 SM 164 KB SMEM + 1:2 全速 FP64 + 600 GB/s NVLink；RTX 3090 仅 100 KB SMEM、FP64 为 1:64，但 FP32 CUDA Core 翻倍。
- **`sm_90` vs `sm_90a`（架构专属后缀 `a`）**：带 `a` 后缀表示 **Architecture-Specific**。像 `wgmma`、部分 TMA 与 FP8 特性**仅保证在 `sm_90a`（Hopper 本代）上二进制兼容**，不承诺向未来架构前向兼容；若只编译 `-arch=sm_90` 而不加 `a`，编译器会拒绝生成 `wgmma` 指令！
- **`sm_100` (B200 数据中心) vs `sm_120` (RTX 50 系列消费级)**：二者同属 Blackwell 家族且都支持 FP4/FP6 Tensor Core，但 **`sm_120` 没有数据中心 `sm_100` 专属的 256 KB TMEM 与 2-CTA `tcgen05` 指令**，依然沿用基于寄存器累加的 `mma.sync` 体系（因此针对 RTX 5060 Ti / 5090 调优时需按 `sm_120` 实测特性边界，切勿照搬 B200 的 `tcgen05` PTX）。

---

## 3. 编写“面向未来”可移植 CUDA 代码的工程准则

1. **Fatbinary + PTX JIT 双保险构建策略**：
   在 CMake / NVCC 中，为当前主流目标架构嵌入原生 SASS（零启动开销），同时为**最高支持虚拟架构保留一份 PTX**，以便未来新显卡通过驱动 JIT 即时编译无缝运行：
   ```cmake
   # 为 Ampere / Ada / Hopper 生成原生 SASS，并额外嵌入 compute_90 PTX 兜底未来架构
   set(CMAKE_CUDA_ARCHITECTURES "80-real;89-real;90-real;90-virtual")
   ```
2. **编译期架构裁剪（`__CUDA_ARCH__`）**：
   注意 `__CUDA_ARCH__` **仅在设备端编译阶段定义**（主机代码里未定义！），且代表当前正在生成的虚拟架构号（如 `800`、`900`、`1200`）：
   ```cpp
   __device__ __forceinline__ void load_tile_adaptive(void* smem, const void* gmem) {
   #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
       // Ampere 及以上走硬件 cp.async 绕过寄存器
       asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                    :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem));
   #else
       // 旧架构回退普通 128-bit 向量化拷贝
       *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
   #endif
   }
   ```
3. **规避已废弃 Runtime API（面向 CUDA 12/13+）**：
   不要再依赖已移除的 `cudaDeviceProp::clockRate` / `memoryClockRate` 字段，统一迁移至 `cudaDeviceGetAttribute(&val, cudaDevAttrClockRate, dev)`；不要把 `warpSize` 硬编码假设成编译期永远不可变的魔法数字外，更不要依赖已废弃的无掩码 `__shfl` / `__ballot`。
4. **拥抱高层零开销抽象（CUTLASS / CuTe / Triton）**：
   随着硬件原语从 `wmma` → `wgmma` → `tcgen05` 剧烈演变，手写裸 PTX 的维护成本呈指数级飙升。现代高性能算子工程普遍基于 **CuTe（Tensor Layout 代数）** 或 **Triton** 编写与微架构解耦的 Tile 描述，把底层 Swizzle、TMA 与流水线调度交给模板库或编译器自动生成。

---

## 4. 高频面试追问

1. **Q：为什么 Hopper 引入了 `sm_90a` 这种“放弃前向兼容”的编译目标？这违背了 CUDA 一直标榜的 PTX 跨代兼容性吗？**
   - **A**：并非违背，而是精准分层。通用 SIMT PTX 指令依然严格保证跨代前向兼容；但像 `wgmma`、`tcgen05` 这类强绑定特定代际硅片微架构（固定 128 线程布局、特定 TMEM 地址格式）的极致张量指令，如果强行要求未来所有新架构硬件永远模拟旧指令布局，会极大束缚芯片创新。`a`（Architecture-specific）与 `f`（Family-specific，Blackwell 新增，如 `sm_100f`）后缀让库作者在“极致压榨当代硅片”与“跨代二进制便携性”之间显式取舍。
2. **Q：Ampere 的 `cp.async` 与 Hopper 的 TMA 都是异步加载 Global 到 Shared Memory，二者最本质的差异是什么？**
   - **A**：① **指令发射者不同**：`cp.async` 仍需要 Warp 内所有 32 个线程各自计算源/目的地址并各自发射指令，仍占用寄存器算地址与 LSU 发射槽；TMA 是**单线程统一发射**（Uniform Instruction），一条指令搬运整个多维 Tile。② **功能完备度不同**：TMA 硬件原生支持越界自动填充 0、硬件 Swizzle 消除 SMEM Bank Conflict，以及 Cluster 内的硬件 Multicast 广播。
3. **Q：如果一台机器既有 RTX 4090 (`sm_89`) 又有 H100 (`sm_90`)，为什么同一份手写 FP8 Tensor Core 代码在 4090 上可能编译不过或行为不同？**
   - **A**：因为 `sm_89` 虽支持 FP8 Tensor Core，但它**不支持 Hopper 的 `wgmma`、TMA 和 Cluster**，只能使用 Warp 级的 `mma.sync.aligned.m16n8k32...e4m3` 指令（类似 Ampere 的编程接口）；且 4090 上 FP8 配合 FP32 累加的吞吐只有 FP8+FP16 累加的一半，而 H100 上 FP8+FP32 累加是全速的。
