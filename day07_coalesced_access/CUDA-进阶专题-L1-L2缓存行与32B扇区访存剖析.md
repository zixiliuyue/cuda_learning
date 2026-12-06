# CUDA 进阶专题：L1 / L2 缓存行与 32B 扇区访存剖析

> **本篇定位**：[Day 07 README](./README.md) 已经用 `stride=1/2/32` 的对比实验建立了合并访问的直觉；本专题下钻到现代 GPU（Volta / Ampere / Hopper / Blackwell）的缓存微架构，剖析 **128B Cache Line 与 32B Sector（扇区）** 的真实事务算账、L1 缓存旁路（`-dlcm=cg`）、只读路径 `__ldg()`、`float4` 对齐红线，以及用 `ncu` 精确诊断 Global Load/Store 效率的方法。  
> **关联阅读**：[Day 07 README](./README.md) · [Day 04 共享内存与 Bank Conflict](../day04_matrix_transpose/CUDA-专题1-共享内存与银行冲突（Bank%20Conflict）.md) · [Day 06 GEMM 优化七重境界](../day06_tiled_matmul/CUDA-专题-GEMM性能优化七重境界.md) · [Day 11 常量与纹理缓存](../day11_constant_texture/CUDA-进阶专题-常量广播缓存与纹理2D空间局部性.md)

---

## 一、128B 缓存行（Cache Line）vs 32B 扇区（Sector）

很多早期资料笼统地说“GPU 一次显存事务是 128 字节”，这在现代架构上已不准确。从 Volta（`sm_70`）直至 Blackwell（`sm_120`），GPU 的 L1 与 L2 缓存采用 **128B Cache Line + 32B Sector（4 个扇区/行）** 的细粒度标签管理：

```text
 1 个 L1/L2 Cache Line = 128 Bytes（管理 Tag 的粒度）
┌─────────────────┬─────────────────┬─────────────────┬─────────────────┐
│   Sector 0      │   Sector 1      │   Sector 2      │   Sector 3      │
│   32 Bytes      │   32 Bytes      │   32 Bytes      │   32 Bytes      │
│  (8 个 float)   │  (8 个 float)   │  (8 个 float)   │  (8 个 float)   │
└─────────────────┴─────────────────┴─────────────────┴─────────────────┘
 ▲                                                                     ▲
 └─ 实际在 L1 ↔ L2 ↔ DRAM 之间传输的最小事务粒度 = 32 Bytes（1 Sector）─┘
```

- **Tag 粒度 = 128B**：L1 缓存槽位按 128 字节分配；
- **数据传输粒度 = 32B（Sector）**：每个 Cache Line 带有 4 位有效掩码（valid bit），L1 未命中向 L2 / HBM 拉取数据时，**仅搬运被 Warp 实际触碰到的 32B 扇区**，而不是无脑搬运整条 128B！

### 真实扇区开销算账表（一个 Warp = 32 线程，各读 1 个 `float` = 128B 有效数据）

| 访存模式 | 覆盖的 32B 扇区数 | L2/DRAM 实际搬运量 | 有效加载效率 (`Load Efficiency`) | 根因解读 |
| :--- | :---: | :---: | :---: | :--- |
| **完美合并（对齐 128B）** | **4 Sectors** | 128 B | **100%** | 32 线程严丝合缝落入 1 条 Cache Line 的 4 个扇区 |
| **偏移 +1 `float`（未对齐）** | **5 Sectors** | 160 B | **80%** | 线程 0..30 跨 4 个扇区，线程 31 溢出到下一行的 Sector 0 |
| **乱序访问同一 128B 区间** | **4 Sectors** | 128 B | **100%** | **硬件按地址集合合并！** 同 Warp 内顺序打乱不影响扇区数 |
| **跨步 `stride = 2`** | **8 Sectors** | 256 B | **50%** | 每扇区 8 个 `float` 中只用到 4 个，一半带宽白白浪费 |
| **跨步 `stride = 8` (32B)** | **32 Sectors** | 1024 B | **12.5%** | 每线程独占 1 个 32B 扇区，扇区数拉满（最差情况！） |
| **广播（32 线程读同一地址）** | **1 Sector** | 32 B | 有效复用 32× | 仅拉取 1 个 32B 扇区即可服务全 Warp |

> **关键认知纠正**：正是因为现代 GPU 的传输粒度是 **32B Sector**，跨步 `stride=8`（32 字节间隔）就已经触及 **32 Sectors/Warp 的最差下界**；继续增大到 `stride=32`（128 字节）在 L2 扇区数上与 `stride=8` 相同，但会额外耗尽 L1 缓存槽位并触发更严重的 TLB / DRAM Row Buffer 冲突！

---

## 二、L1 缓存控制与旁路策略（`-Xptxas -dlcm=cg`）

默认情况下，全局内存读经过 **L1 + L2**（`ca`，Cache at All levels）。但在两类典型场景下，经过 L1 反而会拖慢性能：
1. **流式一次性访问（Streaming Read-Once）**：每个元素只读一次，进 L1 只会驱逐真正需要复用的热点数据（如邻域或寄存器溢出到本地内存的 LMEM 数据）。
2. **极度离散的随机访存**：虽然物理传输按 32B 扇区，但 L1 Tag 占位按 128B，频繁替换造成 L1 颠簸（Thrashing）。

可通过编译参数或内联 PTX 指令精细控制缓存策略：

| 控制方式 | PTX 修饰符 | 含义与适用场景 |
| :--- | :--- | :--- |
| `-Xptxas -dlcm=ca`（默认） | `ld.global.ca` | 缓存于 L1 和 L2，适合有空间/时间局部性的常规算子 |
| `-Xptxas -dlcm=cg` | `ld.global.cg` | **绕过 L1，仅缓存于 L2**（Cache Global），减轻 L1 污染 |
| 内联 `__ldcs(ptr)` | `ld.global.cs` | **Streaming 提示**（evict-first），优先被 L1/L2 淘汰，保护热数据 |
| 内联 `__ldlu(ptr)` | `ld.global.lu` | **Last Use 提示**，告知缓存读完即失效（适合单次消费的大张量） |

---

## 三、只读数据缓存：`__ldg()` 与 `const __restrict__`

在 Kepler/Maxwell 时代，只读缓存（Read-Only Data Cache）独立于 L1，必须用 `__ldg()` 才能走该旁路；从 Volta 起，**L1 Data Cache 与 Texture/Read-Only Cache 合并为同一块统一 SRAM**，但 `__ldg()` 与 `const __restrict__` 依然极具工程价值：

1. **消除指针别名（Pointer Aliasing）顾虑**：CUDA 编译器无法证明 `const float* in` 与 `float* out` 不重叠，因此不敢把只读数据激进地重排、缓存或提升出循环；加上 **`__restrict__`** 契约后，编译器会自动发射只读加载指令（如 `LDG.E.CONSTANT` / 非一致性只读路径）并大胆做指令重排。
2. **避免不必要的写失效同步**：只读路径不需要维护与写入端的严格一致性跟踪，能以更低延迟服务非对齐/跨步的只读查表。

```cpp
// 生产标准写法：同时标注 const 与 __restrict__，让编译器安全自动启用 __ldg 路径
__global__ void scale_vec4(const float* __restrict__ in, float* __restrict__ out, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        // __ldg 可直接作用于 float4！单条 LDG.E.128 指令吞吐 16 字节
        float4 v = __ldg(reinterpret_cast<const float4*>(in + idx));
        v.x *= 2.0f; v.y *= 2.0f; v.z *= 2.0f; v.w *= 2.0f;
        *reinterpret_cast<float4*>(out + idx) = v;
    }
}
```

---

## 四、`float4` 向量化访存与对齐红线

使用 `float4`（16B，`LDG.E.128` / `STG.E.128`）可将单 Warp 指令数砍为 **1/4**，显著降低指令发射开销并拉满 DRAM 事务并发度（32 线程 × 16B = 512B = 16 个连续 Sector）。但必须严守**自然对齐红线**：

- **硬约束**：`float4*` 解引用的首地址必须是 **16 字节的整数倍**（`reinterpret_cast<uintptr_t>(ptr) % 16 == 0`）。
- **越界/未对齐后果**：CUDA 硬件不支持未对齐的 128-bit 访问！若对未对齐地址强转 `float4*`（例如传入切片 `d_in + 1`），在 GPU 上会直接触发 **`cudaErrorMisalignedAddress (716)`** 运行时崩溃，而非像 x86 CPU 那样静默降速。
- **安全工程模式**：对首尾不对齐的“前缀/后缀”零头元素用标量循环处理，仅对中间满足 16B 对齐的主体区间启用 `float4`。用 `compute-sanitizer --tool memcheck ./app` 可精确定位任何非法对齐访问。

---

## 五、`ncu` 访存效率黄金诊断指标

用 Nsight Compute 一键量化你的 Kernel 到底浪费了多少扇区带宽：

```bash
ncu --metrics \
  l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
  l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
  l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio,\
  smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,\
  smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct \
  ./coalesced_access
```

| 指标名称 | 理想值 | 异常信号与排查方向 |
| :--- | :---: | :--- |
| `average_t_sectors_per_request`（32-bit `float` 读） | **4.0** | `> 4.0`（如 5.0 或 16.0）说明存在**地址未对齐或跨步访存**；若是 `float4` 则理想值为 **16.0** |
| `average_data_bytes_per_sector_..._ld.pct` (Global Load Eff) | **100%** | 反映每拉回 32B 扇区中真正被线程用掉的字节比例；`< 80%` 需重构数据结构（如 AoS 转 SoA） |
| `average_data_bytes_per_sector_..._st.pct` (Global Store Eff) | **100%** | 写入非合并（如朴素转置）会导致写扇区利用率暴跌，应引入 Shared Memory 中转（见 [Day 04](../day04_matrix_transpose/CUDA-专题1-共享内存与银行冲突（Bank%20Conflict）.md)） |
