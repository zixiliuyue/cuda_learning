# CUDA 进阶专题 1：共享内存（Shared Memory）与银行冲突（Bank Conflict）

> 系列导航：[核心概念问答总结](../day02_vector_add/CUDA-GPU架构核心概念问答总结.md) · **专题 1：共享内存与银行冲突（本篇 · Day 04）** · [专题 2：双缓冲流水线](../day91_tensor_core_wmma/CUDA-专题2-双缓冲流水线实战（CUDA与Ascend%20C）.md) · [专题 3：算子融合](../day54_fused_inference/CUDA-专题3-算子融合（Kernel%20Fusion）实战案例.md)  
> 整理日期：2026-12-06

---

## 一、为什么光靠「全局内存合并访问」还不够？

在[前一篇](../day02_vector_add/CUDA-GPU架构核心概念问答总结.md)里我们讲过，CUDA 性能优化的第一黄金法则是**全局内存合并访问（Memory Coalescing）**——让一个 Warp 的 32 个线程访问连续地址。

但现实算子里，**读和写往往无法同时连续**。最经典的例子就是**矩阵转置（Matrix Transpose）**：

```cpp
// 朴素转置：读连续，写跨步！
out[col * height + row] = in[row * width + col];
```

- 按行读 `in[row][col]`：相邻 `threadIdx.x` 访问相邻地址 → **完美合并读**；
- 按列写 `out[col][row]`：相邻 `threadIdx.x` 地址间隔 `height * 4` 字节 → **灾难性非合并写**，每次写入触发 32 次独立显存事务，实测带宽暴跌 5×~10×。

**破局思路**：引入 SM 片上高速中转站——**共享内存（Shared Memory）**：

1. **阶段 1（Global → Shared）**：按行**合并读**取一块 $32 \times 32$ 的 Tile，存入共享内存；
2. `__syncthreads()` 等待块内所有线程搬完；
3. **阶段 2（Shared → Global）**：在片上做索引转置，再按行**合并写**回全局显存。

至此，全局显存的读和写全部实现了 100% 合并访问。但如果不懂共享内存的底层硬件结构，这一步立刻会踩进另一个性能黑洞——**银行冲突（Bank Conflict）**。

---

## 二、Shared Memory 的硬件本质与参数特征

Shared Memory 位于每个 SM 内部，与 L1 Cache 共享同一块片上高速 SRAM（Unified Data Cache）：

| 存储层次 | 物理位置 | 典型延迟 | 典型聚合带宽 | 作用域 |
| :--- | :--- | :---: | :---: | :--- |
| **寄存器（Registers）** | SM 内部 | ~1 周期 | >100 TB/s | 单线程私有 |
| **共享内存（Shared Memory）** | SM 片上 SRAM | **~20~30 周期** | **~15~30 TB/s** | **单个 Block 内共享** |
| **L2 Cache** | 芯片全局共享 | ~200 周期 | ~5~10 TB/s | 全 GPU 共享 |
| **全局显存（HBM / GDDR）** | 片外显存颗粒 | **300~800 周期** | 0.5~3.35 TB/s | 全 GPU 共享 |

- **容量**：每 SM 通常为 48 KB ~ 228 KB（如 Ampere/Hopper/Blackwell 支持动态配置，超过 48 KB 需通过 `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` 申请）。
- **声明方式**：
  - 静态：`__shared__ float tile[32][33];`（编译期确定大小）
  - 动态：`extern __shared__ float smem[];`（Kernel 启动时通过第三个尖括号参数 `<<<grid, block, bytes>>>` 指定）

### 2.1 Shared Memory 是不是就是 L1 Cache？

**不是同一个东西，但它们住同一套物理硬件里**——可以理解成**同一块片上 SRAM 划出来的两间功能不同的房间**：

1. **物理层（Unified Data Cache）**：从 Volta 及之后的现代架构起，每个 SM 内部只有一整块片上高速 SRAM，按比例一分为二：一部分划给 **Shared Memory**，剩下的自动划给 **L1 Cache**；还可通过 `cudaFuncSetAttribute(..., cudaFuncAttributePreferredSharedMemoryCarveout, ...)` 动态调节切分比例（Carveout）。
2. **逻辑层（完全不同的管理机制）**：

| 对比维度 | **Shared Memory（共享内存）** | **L1 Cache（一级缓存）** |
| :--- | :--- | :--- |
| **管理方式** | **程序员显式管理**（`__shared__` 申请并手动搬运） | **硬件全自动管理**（对程序员透明，无法手动指定留存） |
| **数据驻留性** | **绝不被硬件踢出**：只要 Block 没结束，数据 100% 留在片上 | **随时可能被淘汰**：缓存满时按硬件策略被新数据顶掉 |
| **核心用途** | Block 内多线程协作交换数据（配合 `__syncthreads()` 与 32-Bank 优化） | 自动缓存 Global / Local Memory 读取，加速重复访存 |
| **地址空间** | 独立的 `__shared__` 片上空间（不占全局显存） | Global / Local Memory 地址的片上临时副本 |

> **一句话类比**：L1 Cache 是硬件帮你顺手留一份的“自动缓存”，满额即淘汰；Shared Memory 是程序员亲手写进代码里的“片上高速草稿本”，保证 Block 算完前稳稳留在片上不丢失。

---

## 三、32-Bank 交错映射与银行冲突原理

为了让一个 Warp（32 线程）能在**同一个时钟周期**并行完成 32 次片上读写，GPU 将共享内存物理划分为 **32 个完全独立的存储体（Bank 0 ~ Bank 31）**。

### 3.1 地址到 Bank 的映射公式

每个 Bank 的位宽为 **4 字节（32-bit，恰好一个 `float` 或 `int`）**，连续的 4 字节数据像发扑克牌一样轮流映射到 32 个 Bank：

$$\text{Bank ID} = \left\lfloor \frac{\text{字节偏移量}}{4} \right\rfloor \bmod 32$$

| `float` 索引 | 0 | 1 | 2 | ... | 31 | 32 | 33 | ... | 63 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **字节地址** | 0 | 4 | 8 | ... | 124 | 128 | 132 | ... | 252 |
| **所属 Bank** | **Bank 0** | **Bank 1** | **Bank 2** | ... | **Bank 31** | **Bank 0** | **Bank 1** | ... | **Bank 31** |

### 3.2 四种访问情形（银行柜台类比）

把 32 个 Bank 想象成银行大厅里的 **32 个平行柜台**，Warp 是同时冲进大厅的 **32 名客户**：

| 访问模式 | 现象说明 | 硬件耗时 | 结论 |
| :--- | :--- | :---: | :--- |
| **1. 一对一映射（无冲突）** | 32 个线程访问 32 个不同 Bank（哪怕顺序打乱也无所谓） | **1 周期** | 完美，带宽 100% |
| **2. 广播（Broadcast）** | 多个（甚至全部 32 个）线程**读取同一个 32-bit 地址** | **1 周期** | **无冲突**，硬件读一次直接广播 |
| **3. 子组广播（Multicast）** | 例如 16 线程读地址 A（Bank 0）、16 线程读地址 B（Bank 1） | **1 周期** | **无冲突**，现代 GPU 原生支持 |
| **4. N-way Bank Conflict** | N 个线程访问**同一个 Bank 的不同地址**（如 `arr[0]` 与 `arr[32]` 都在 Bank 0） | **N 周期** | 硬件被迫**串行排队**，吞吐降至 $1/N$ |

> **关键细节**：
> - **Bank Conflict 只发生在同一个 Warp 的 32 个线程之间**；不同 Warp 之间不会发生 Bank Conflict。
> - **不同数据宽度**：
>   - `float` / `int`（4B）：最标准，步长为奇数时一定无冲突，步长为 32 的倍数时触发最惨 32-way 冲突；
>   - `half` / `bf16`（2B）：2 个连续元素落在同一 Bank，按 32-bit 读取时每 2 线程共享同一 4B 字（属于广播/合并服务），但在向量化 `half2`（4B）下完全等价于 `float`；
>   - `float4`（16B）：一次 128-bit 事务在硬件上拆成多个子阶段执行，**更需要配合 Swizzle 或精确步长对齐**，否则极易出现隐蔽的多路冲突。

---

## 四、经典实战：为什么 `tile[32][32]` 转置会触发 32-way 冲突？

看下面这段看似完美的共享内存矩阵转置代码：

```cpp
__shared__ float tile[32][32];  // ❌ 隐藏了 32-way Bank Conflict！

// 写入：按行写，threadIdx.x = 0..31 -> Bank 0..31（无冲突）
tile[threadIdx.y][threadIdx.x] = in[y * width + x];
__syncthreads();

// 读取：按列读！当 threadIdx.y 固定为 0，threadIdx.x = 0..31 时：
// 线程 0 读 tile[0][0]  -> 索引 0   -> Bank 0
// 线程 1 读 tile[1][0]  -> 索引 32  -> Bank 0
// 线程 2 读 tile[2][0]  -> 索引 64  -> Bank 0
// ...
// 线程 31 读 tile[31][0] -> 索引 992 -> Bank 0
out[ty * height + tx] = tile[threadIdx.x][threadIdx.y];
```

同一 Warp 的 32 个线程全挤在 **Bank 0** 柜台前办理不同地址的读取，硬件不得不将 1 条读取指令拆成 **32 次串行事务**，共享内存速度直接暴跌 32 倍！

---

## 五、两大消除武器：Padding vs XOR Swizzle

### 武器 1：Padding（列宽 +1，简单直接）

只需在声明共享内存时把列数从 `32` 改成 `32 + 1`：

```cpp
constexpr int TILE = 32;

__global__ void transpose_padding(const float* __restrict__ in,
                                  float* __restrict__ out,
                                  int width, int height) {
    // ✅ 每行多加 1 个 float 占位，让相邻行同列元素错开 1 个 Bank
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < width && y < height) {
        tile[threadIdx.y][threadIdx.x] = in[y * width + x];
    }
    __syncthreads();

    int tx = blockIdx.y * TILE + threadIdx.x;
    int ty = blockIdx.x * TILE + threadIdx.y;
    if (tx < height && ty < width) {
        out[ty * height + tx] = tile[threadIdx.x][threadIdx.y];
    }
}
```

看看 `+1` 之后的 Bank 分布：

| 线程 `threadIdx.x` | 访问元素 | 线性索引 `r * 33 + 0` | `idx % 32`（Bank ID） |
| :---: | :--- | :---: | :---: |
| 0 | `tile[0][0]` | 0 | **Bank 0** |
| 1 | `tile[1][0]` | 33 | **Bank 1** |
| 2 | `tile[2][0]` | 66 | **Bank 2** |
| ... | ... | ... | ... |
| 31 | `tile[31][0]` | 1023 | **Bank 31** |

- **按行写**：同行的 32 个元素依然连续占满 Bank 0~31 → **0 冲突**；
- **按列读**：同列的 32 个元素精准散落到 Bank 0~31 → **0 冲突**！

---

### 武器 2：XOR Swizzle（异或重映射，CUTLASS / FlashAttention 工业级方案）

**Padding 的两个局限**：
1. 多浪费了一小块共享内存（在 Tensor Core 大 Tile 场景下，共享内存寸土寸金，哪怕多出几 KB 都可能让 SM 少驻留一个 Block）；
2. 若使用 `float4`（16B）或 `cp.async` 16 字节指令写入，`+1`（4 字节）会直接破坏 **16 字节地址对齐**，迫使你补 `+4`（浪费 12.5% 共享内存，且 `36 % 32 = 4` 仍可能冲突）。

**Swizzle 的核心直觉**：
- **Padding** 改的是“容器大小”（每行多塞空位把下一行挤斜）；
- **Swizzle** 不改容器大小（还是 `32×32`），改的是**“门牌号规则”**——存进同一行之前，按行号把各列的物理座位号做一次**按位异或（XOR `^`）洗牌**。

#### 第一步：先在 `tile[32][32]`（标量 `float`）上看“洗牌”怎么消冲突

规定一套统一规则：**逻辑坐标 `(row, col)` 必须存到物理位置 `tile[row][col ^ row]`**。

以原本全撞在 **Bank 2** 的第 `col = 2` 列为例，看看洗牌后每个元素落在哪个 Bank：

| 逻辑元素 `(row, col=2)` | 物理列号 `2 ^ row` | 物理位置 | 所属 Bank（`phys_col % 32`） |
| :--- | :---: | :--- | :---: |
| `(0, 2)` | `2 ^ 0 = 2` | `tile[0][2]` | **Bank 2** |
| `(1, 2)` | `2 ^ 1 = 3` | `tile[1][3]` | **Bank 3** |
| `(2, 2)` | `2 ^ 2 = 0` | `tile[2][0]` | **Bank 0** |
| `(3, 2)` | `2 ^ 3 = 1` | `tile[3][1]` | **Bank 1** |
| ... | ... | ... | ... |
| `(31, 2)` | `2 ^ 31 = 29` | `tile[31][29]` | **Bank 29** |

- **按列读（如第 2 列）**：原本堆在 `Bank 2` 的 32 个元素，被打散到 `Bank 2, 3, 0, 1, ..., 29` 这 **32 个不同 Bank** → **0 冲突**！
- **按行写（如第 2 行 `col = 0..31`）**：`0^2=2, 1^2=3, 2^2=0, 3^2=1...` 只是把 `0..31` 两两对调位置（数学上的**双射**），绝不会两个元素抢同一个物理格子，也依然覆盖全部 32 个 Bank → **0 冲突**！

#### 第二步：为什么读写代码都用 `^` 就能对应上？

```cpp
// Swizzle 风格写入与读取（以 32x32 float 为例，无需 +1 占位）
// 统一门牌规则：逻辑 (r, c) <-> 物理 tile[r][c ^ r]
__shared__ float tile[32][32];

// 1. 写入：当前线程负责逻辑 (r = threadIdx.y, c = threadIdx.x)
int swiz_x = threadIdx.x ^ threadIdx.y;
tile[threadIdx.y][swiz_x] = val;
__syncthreads();

// 2. 读取（转置）：现在要取转置后的逻辑元素 (r = threadIdx.x, c = threadIdx.y)
//    按同一套门牌规则代入 (r, c)，物理列号就是 c ^ r = threadIdx.y ^ threadIdx.x
int read_col = threadIdx.y ^ threadIdx.x;
float out_val = tile[threadIdx.x][read_col];
```

> **注意**：阶段 2 用 `threadIdx.y ^ threadIdx.x` 并不是在做“逆运算”，而是因为转置后你想读的是逻辑位置 `(r = tx, c = ty)`，代入同一套存储规则 `tile[r][c ^ r]` 自然就得到 `tile[tx][ty ^ tx]`（同时因 `^` 满足 `(a ^ b) ^ b = a`，从物理坐标反推逻辑坐标也同样只需再 `^ r` 一次）。

#### 第三步：工业界为何常用 $8 \times 8$（16B Chunk）表格讲 Swizzle？

CUTLASS / FlashAttention 为了跑满带宽，通常用 `float4` 或 `cp.async` **一次搬运 16 字节（即 4 个连续 `float` 打包成 1 个 16B Chunk）**。此时：
- 一行 `32` 个 `float`（128 字节）= **`8` 个 16B Chunk**（块号 `0 ~ 7`，每块内部 4 个 `float` 必须紧挨着，才能保住 16 字节对齐）。
- 因此不再拆散单个 `float`，而是**以 16B Chunk 为最小颗粒做洗牌**：$\text{phys\_chunk} = \text{chunk\_col} \oplus \text{row}$：

| `row \ chunk_col` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| **1** | 1 | 0 | 3 | 2 | 5 | 4 | 7 | 6 |
| **2** | 2 | 3 | 0 | 1 | 6 | 7 | 4 | 5 |
| **3** | 3 | 2 | 1 | 0 | 7 | 6 | 5 | 4 |

- **任意一行 / 任意一列**：8 个 Chunk 编号互不重复 → 落入不同 Bank 组，**无冲突**；
- **每个 Chunk 内部 4 个 `float` 不动**：天然保持 **16 字节完美对齐**，且 **0 字节内存浪费**！

| 方案对比 | 额外 SMEM 开销 | 16B 对齐友好度 | 实现难度 | 适用场景 |
| :--- | :---: | :---: | :---: | :--- |
| **Padding (`+1`)** | 约 +3% | 破坏 16B 对齐（需改 `+4`） | 极简 | 矩阵转置、常规标量分块 Kernel |
| **XOR Swizzle** | **0%** | **完美保持 16B/128B 对齐** | 中等 | CUTLASS、FlashAttention、`cp.async` + `ldmatrix` |

---

## 六、如何用 Nsight Compute (`ncu`) 实测定位 Bank Conflict？

不要靠猜，用 `ncu` 一条命令直接看硬件计数器：

```bash
ncu --metrics \
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
  ./matrix_transpose.exe
```

- `..._op_ld.sum`：共享内存**读**产生的银行冲突总次数（理想值 = `0`）；
- `..._op_st.sum`：共享内存**写**产生的银行冲突总次数（理想值 = `0`）。

---

## 七、面试高频快问快答

1. **Q：同一个 Warp 的 32 个线程同时读 `smem[0]` 会 Bank Conflict 吗？**  
   **A：不会。** 读相同地址触发硬件广播（Broadcast），1 个周期完成。但如果是 32 线程同时**写**同一地址，结果未定义（竞态），不是冲突问题而是正确性 Bug。
2. **Q：`__shared__ float s[32][32]` 在 Tiled GEMM 里一定有 Bank Conflict 吗？**  
   **A：看读法。** 矩阵 A 按列或广播读、矩阵 B 按行读——如果内层循环里 Warp 内所有线程读同一个 `As[ty][k]`，那是广播（无冲突）；读不同行的 `As[ty][k]`（如 `ty` 随 `threadIdx.x` 变化）才会冲突。
3. **Q：怎么记住 Bank Conflict 的核心心法？**  
   **A：相邻线程访问共享内存时，字节偏移步长尽量选奇数（如 4B、12B），避开 32 的偶数倍；矩阵转置加 `+1` Padding，向量化/Tensor Core 用 XOR Swizzle。**

---

> **本仓库配套实操**：[本目录实战 README](./README.md) · [day06_tiled_matmul](../day06_tiled_matmul/README.md) · [Speed-Demon-Cuda/04_memory](../Speed-Demon-Cuda/04_memory) · [day35_nsight_profiling](../day35_nsight_profiling/README.md)
