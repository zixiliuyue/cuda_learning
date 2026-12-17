# Day 4: 矩阵转置 — 错误处理与调试基础

## 学习目标

1. 完整的 CUDA 错误处理流程
2. 使用 `CUDA_SAFE_CALL` 宏包裹所有 CUDA API 调用
3. 使用 `CHECK_KERNEL_ERROR` 检查异步 Kernel 错误
4. 理解非合并内存访问（转置天然存在）
5. 使用 `printf` 在 Kernel 中进行调试

## 核心概念

### 转置的内存访问模式

```cpp
// 读取: 连续访问（合并）
float val = d_in[row * width + col];

// 写入: 跨行跳跃（非合并）
d_out[col * height + row] = val;
```

### 错误处理宏

```cpp
CUDA_SAFE_CALL(cudaMalloc(&ptr, size));     // 检查 API 错误
CHECK_KERNEL_ERROR();                        // 检查 Kernel 错误
```

## 编译与运行

```powershell
cd day04_matrix_transpose
.\build.bat
.\build\Release\matrix_transpose.exe
```

---

## 验收标准

达到以下几点，说明你已掌握本天内容：

1. 调试版本 Kernel 打印出少量 `[Debug] Thread(x,y): in[..]=.. -> out[..]` 信息，说明你能用 Kernel 内 `printf` 观察线程行为，并理解为何限定 `blockIdx==0 && threadIdx<2` 只让少量线程打印。
2. 输入矩阵按 `in[row][col] = row * COLS + col` 初始化，转置结果左上角 4×4 与 CPU 参考一致，性能总结的「结果验证」显示 **通过**。
3. 「错误处理演示」两段正常执行：演示 1 成功捕获错误方向 `cudaMemcpy` 的错误码，演示 2 打印设备最大 Block 维度并判定当前 `(16,16)` 配置合法，说明你掌握 `CUDA_SAFE_CALL` / `CHECK_KERNEL_ERROR` / `cudaGetLastError` 的用法。
4. 能解释转置 Kernel 中读取 `d_in[row*width+col]` 是合并访问、写入 `d_out[col*height+row]` 是非合并访问，并理解这是转置性能受限的根源。

## 动手挑战

基于 [main.cu](src/main.cu) 中的 `matrix_transpose_kernel` 循序渐进地练习：

1. **扩大调试范围**：修改调试 Kernel 的打印条件（如放宽到 `threadIdx.x < 4 && threadIdx.y < 4`，或换一个 Block），验证线程 (x,y) 与输入/输出一维索引的对应关系。
2. **共享内存优化转置**：新增一个使用 `__shared__ float tile[16][16]` 的转置 Kernel，先按行合并读入共享内存、`__syncthreads()` 后再按合并方式写回，对比它与朴素版本的 Kernel 耗时。
3. **消除 Bank Conflict**：在上一步基础上把共享内存数组改为 `tile[16][16+1]`（padding 一列），观察耗时是否进一步下降，理解 Bank Conflict 的影响（衔接 Day 6）。

---

## 图解与交互演示

> 🎬 **交互式演示 PPT**：[打开 Day 04 矩阵转置与 32-Bank 银行冲突模拟器](assets/day04_bank_conflict_slides.html)（支持实时切换 `PAD=0` vs `PAD=1` 并观察 32 个物理 Bank 的并发命中分布）。

---

## 学习笔记与扩展讨论总结

围绕 [main.cu](src/main.cu) 中的 `matrix_transpose_kernel` 与 [Day 04 交互演示](assets/day04_bank_conflict_slides.html) 展开的零基础直觉与原理梳理。

### 1. 数学基础回顾：什么是矩阵转置（行列互换）？

把矩阵看成一张 Excel 表格，**转置（数学记作 $A^T$）**就是把表格**沿左上到右下的主对角线“翻个面”**：原来的每一行横着变竖着成为新矩阵的列，原来的每一列竖着变横着成为新矩阵的行。

用 `2 行 × 3 列` 的长方形矩阵最容易看清形状变化：

```text
原矩阵 A（2 行 3 列）：
第 0 行： [ 1,  2,  3 ]
第 1 行： [ 4,  5,  6 ]

        ↓  转置（第 0 行变第 0 列，第 1 行变第 1 列）

新矩阵 A^T（3 行 2 列）：
第 0 行： [ 1,  4 ]   ← 原来第 0 列 [1, 4] 躺平了
第 1 行： [ 2,  5 ]   ← 原来第 1 列 [2, 5] 躺平了
第 2 行： [ 3,  6 ]   ← 原来第 2 列 [3, 6] 躺平了
```

* **二维坐标互换**：原矩阵任意元素位置为 `(row, col)`，转置后在新矩阵的位置就是 `(col, row)`，即 `out[col][row] = in[row][col]`（形状由 `height × width` 变为 `width × height`）。
* **一维显存下标推演**（按 C/C++ 行优先展平）：
  * 原矩阵每行有 `width` 个元素（如上例 `width = 3`，一维排布 `[1, 2, 3 | 4, 5, 6]`）：元素 `(row, col)` 的下标为 `row * width + col`。例如数字 `2`（`row=0, col=1`）位于 `in[0 * 3 + 1] = in[1]`。
  * 新矩阵每行只有 `height` 个元素（如上例 `height = 2`，一维排布 `[1, 4 | 2, 5 | 3, 6]`）：新位置 `(col, row)` 的下标为 `col * height + row`。同一数字 `2`（`col=1, row=0`）恰好写入 `out[1 * 2 + 0] = out[2]`。

### 2. 什么叫「朴素转置」？为什么「读合并、写必跨步」？

* **什么叫「朴素转置」（Naive Transpose）**：指不借助任何片上缓存技巧、照着数学定义直接“读全局显存 → 写全局显存”的原始实现，即 [main.cu](src/main.cu) 中的 `matrix_transpose_kernel`（用于与后续 Shared Memory 优化版 `matrix_transpose_shared_kernel` 做对比）：
  ```cpp
  float val = d_in[row * width + col];   // 1. 直接从全局显存读
  d_out[col * height + row] = val;       // 2. 直接写回全局显存
  ```
* **为什么「读合并、写必跨步」**？
  GPU 读写全局显存按连续的内存块（32B Sector / 128B Cache Line）整块搬运，而不是按单个 `float` 零散搬运。同一线程束内，`threadIdx.x`（简称 `tx`）是连续递增的（`0, 1, 2, ...`）。取 `row = 0`、`col = tx` 代入上述两行代码（先以 `4 × 4`、`width = height = 4` 为例）：
  * **读取合并**：`tx = 0, 1, 2, 3` 分别读取 `d_in[0], d_in[1], d_in[2], d_in[3]` —— 地址紧挨着（相邻只差 `4B`），GPU 一趟打包读完。
  * **写入跨步**：`tx = 0, 1, 2, 3` 分别写入 `d_out[0], d_out[4], d_out[8], d_out[12]` —— 在 `main.cu` 真实的 `1024 × 1024` 矩阵（`height = 1024`）中，相邻线程写入地址直接间隔 `1024 × 4B = 4 KB`，被迫拆成多次分散的显存写事务，带宽暴跌。
* **为什么说“必”跨步**？即便反过来让相邻线程按行连续写入 `d_out`，读取 `d_in` 时也必然变成按列跳跃读取（变成“读跨步、写合并”）。只要直接读写全局显存，横着连续则竖着必跨步，无法两端同时合并——这正是后续引入 **Shared Memory 两步中转**与 **`+1` Padding 消除 Bank Conflict** 的根本动机（详见 [CUDA-专题1-共享内存与银行冲突（Bank Conflict）.md](CUDA-%E4%B8%93%E9%A2%981-%E5%85%B1%E4%BA%AB%E5%86%85%E5%AD%98%E4%B8%8E%E9%93%B6%E8%A1%8C%E5%86%B2%E7%AA%81%EF%BC%88Bank%20Conflict%EF%BC%89.md)）。

### 3. 矩阵转置的实际工程意义与教学定位

* **实际工程与 AI 场景中的作用**：
  1. **大模型与深度学习计算对齐**：全连接层（Linear）计算 $y = x W^T$ 需将权重按特征维度对齐；Transformer 注意力机制 $\text{softmax}(Q K^T / \sqrt{d}) V$ 中的 $K^T$ 也是转置，用来让 Query 与 Key 对齐计算点积相似度。
  2. **数据排布格式转换（Layout Transform）**：在 `NCHW` 与 `NHWC` 张量格式之间转换，或适配行优先与列优先数学库接口。
  3. **把“竖列”翻成“横行”加速后续访存**：需要对矩阵按列做 Softmax、求和或归一化时，先转置成按行连续存放，后续计算即可全部享受合并读取。
  4. **图像与矩阵变换**：图像 90° 旋转、镜像翻转等操作的基础。
* **在 CUDA 课程中的教学定位**：Day 2 向量加法与 Day 3 矩阵加法的读写方向一致，按直觉写天然就是合并访问；转置几乎没有数学计算（纯搬运），却天然存在“读合并、写跨步”的访存死结，是理解 **Shared Memory 分块优化** 与 **Memory-Bound 瓶颈** 最干净的试金石。

---

### 4. Shared Memory 分块转置（`Block(32, 8)`）的两个常见坐标误区

结合 [main.cu](src/main.cu) 中 `matrix_transpose_shared_kernel` 的配置（`1024×1024` 矩阵、`Grid(32, 32)`、`Block(32, 8)`、`TILE_DIM = 32`、`TILE_BLOCK_ROWS = 8`）：

* **误区 A：看到 `j += 8` 乘以 `width(1024)`，误以为同一批 Warp 在“按列读 `d_in`”**
  * **核心区分**：GPU 判断是否“按行合并访问”，看的是**同一条指令执行瞬间，同一个 Warp 的 32 个线程同时访问的地址是否连续**，而不是看单个线程在 `for` 循环各轮次之间的纵向跳跃。
  * **具体举例**（假设当前处理 `blockIdx = (0, 0)`、`width = 1024`，看第 3 个 Warp：`threadIdx.y = 2`，`threadIdx.x = 0..31`）：
    * 在 **`j = 0` 这一瞬间**：这 32 个线程的 `y`（`= 2`）和 `j`（`= 0`）**完全相同**，唯一变化的是 `x = threadIdx.x`（从 `0` 递增到 `31`）。
    * 它们同时读取 `d_in[2 * 1024 + 0]` 到 `d_in[2 * 1024 + 31]`，物理地址完全连续（同一行的 128 字节），是标准的**按行合并读**。
    * `j` 每次加 `8` 乘以 `1024`，是**下一轮循环（时间维度）**时，这个 Warp 整体往下跨 8 行去按行读取第 `10`、`18`、`26` 行的连续 32 个元素。

* **误区 B：每个线程总共读 4 行，为什么 `j` 每次加 `8`（`0, 8, 16, 24`）而不是加 `1`？**
  * 因为 Block 纵向已经有 `8` 个线程（`threadIdx.y = 0..7`，即 8 个 Warp）在同时干活，每一轮循环就已经同时读完 8 行，下一轮必须跳过这 8 行：
    * **第 1 轮（`j = 0`）**：Warp 0..7 同时读取 Tile 的 **第 0 ~ 7 行**。
    * **第 2 轮（`j = 8`）**：跳过已读完的 8 行，同时读取 **第 8 ~ 15 行**。
    * **第 3 轮（`j = 16`）**：读取 **第 16 ~ 23 行**。
    * **第 4 轮（`j = 24`）**：读取 **第 24 ~ 31 行**。
  * 换从单个 Warp 视角看：Warp 0（`threadIdx.y = 0`）依次读第 `0, 8, 16, 24` 行；Warp 2（`threadIdx.y = 2`）依次读第 `2, 10, 18, 26` 行；Warp 7（`threadIdx.y = 7`）依次读第 `7, 15, 23, 31` 行——**每个线程正好读 4 行，4 轮 × 8 行 = 32 行铺满整个 Tile**。
  * **对比思考**：如果改成 `y = blockIdx.y * 32 + threadIdx.y * 4` 配合 `j = 0, 1, 2, 3`（每次加 1），功能上也对，但同一轮里 8 个 Warp 会分散读第 `0, 4, 8, 12, 16, 20, 24, 28` 行；而 `j += 8` 让 8 个 Warp 在同轮紧邻着读第 `0..7` 行，Cache 空间局部性更好，且改 `TILE_BLOCK_ROWS` 时无需修改坐标公式。

---

### 5. C/C++ 二维数组下标防反：`tile[y][x]` 而不是 `tile[x][y]`

声明 `__shared__ float tile[TILE_DIM][TILE_DIM + PAD];` 时，容易把平面坐标 `(x, y)` 套进 `[ ][ ]` 里导致行列看反。

* **黄金法则**：C/C++ 二维数组永远是**先行后列（Row-Major）**，即 **`tile[行(y)][列(x)]`**，最右边的下标变化最快、物理地址连续：
  * 第 1 维 `[TILE_DIM]`：总行数（纵向 `y` 坐标）。
  * 第 2 维 `[TILE_DIM + PAD]`：每行列数（横向 `x` 坐标）。
* **代入第 3 个 Warp（`threadIdx.y = 2`，`threadIdx.x = 0..31`，`j = 0`）对照阶段 1 与阶段 2**：
  * **阶段 1 写共享内存**：`tile[threadIdx.y + j][threadIdx.x]`
    * 行号固定为 `2`，列号从 `0` 递增到 `31` → 写入 `tile[2][0] ~ tile[2][31]`（**按行写**，地址连续，0 冲突）。
  * **阶段 2 读共享内存**：`tile[threadIdx.x][threadIdx.y + j]`
    * 行号从 `0` 递增到 `31`，列号固定为 `2` → 读取 `tile[0][2] ~ tile[31][2]`（**按列读**，这才是 `PAD = 0` 触发 32-way Bank Conflict 的位置）。

---

### 6. `PAD` 与 `32-way Bank Conflict` 的硬件真相

* **`PAD` 是什么的缩写？**
  `PAD` = **Padding（填充 / 补齐）**。`PAD = 1` 表示在共享内存每一行末尾多留 1 个不使用的 `float`（4 字节）空位，使行跨度从 `32` 变为 `33`，刻意错开相邻行同一列的 Bank 映射。
* **澄清盲区：`32-way Bank Conflict` 是“每个线程只需要 1 个元素却要读整行”吗？**
  * **不是“读整行”**（读整段/整块是 Global Memory Cache Line 的行为）。Shared Memory 是片上高速 SRAM，没有 Cache Line 的说法，它在硬件上像 **32 个并行的数据通道 / 32 个银行柜台（Bank 0 ~ Bank 31）**，每个通道每次能独立处理 `4` 字节（1 个 `float`）。
  * **冲突的本质是“32 个人挤进同一个窗口排队”**：
    * `PAD = 0` 按列读 `tile[0..31][2]` 时，**每个线程确实只读自己要的那 1 个 `float`**，但因为下标 `0*32+2, 1*32+2, ..., 31*32+2` 对 `32` 取模全都等于 **`2`**，32 个**不同地址**的请求全撞进了 **Bank 2** 这 1 条通道里，其余 31 条通道全空着。
    * 单个 Bank 同一拍只能服务 1 个不同地址，导致原本 1 拍并发取完的操作被迫在 Bank 2 里**排队串行 32 次**，这就是 **32-way Bank Conflict**。
  * **唯一例外（广播 Broadcast）**：如果 32 个线程读的是同一个 Bank 里的**完全相同的地址**（例如大家都读 `tile[0][2]`），硬件会读一次后直接广播给所有线程，**不触发冲突**。

---

### 7. `tile[32][32]` vs `tile[64][64]`：Bank 数量与存储容量的区别

申请 `__shared__ float tile[32][32]` 或 `tile[64][64]` 时，**实际能用的 Bank 并不是 `32×32` 或 `64×64` 个——硬件上的 Bank 数量永远只有固定的 `32` 个！**

把 32 个 Bank 想象成 **32 个文件柜（通道）**，每个柜子里面有**很多层抽屉（容量）**：
* **编译器先把二维数组按行铺成一维数组**，**硬件再像发扑克牌一样，每 `4` 字节（1 个 `float`）轮流发给 Bank 0 ~ Bank 31**。
* 公式永远是：$\text{Bank} = (\text{row} \times \text{每行跨度} + \text{col}) \bmod 32$。

| 数组声明 | 总容量 | 硬件 Bank 数 | 每个 Bank 存多少 `float`（抽屉层数） | 每行发牌情况 |
| :--- | :---: | :---: | :---: | :--- |
| `tile[32][32]` | `1024` 个（4 KB） | **32 个** | `1024 / 32 = 32` 个 | 每行刚好发满 1 圈（`0..31`） |
| `tile[64][64]` | `4096` 个（16 KB） | **32 个** | `4096 / 32 = 128` 个 | 每行发牌绕 2 圈（`0..31` 再 `0..31`） |

#### `PAD = 0` vs `PAD = 1` 在 32 个 Bank 上的分布图（以 `32×32` 为例）

* **`PAD = 0`（跨度 `32`）**：$\text{Bank} = (\text{row} \times 32 + \text{col}) \bmod 32 = \text{col} \bmod 32$ —— **竖直对齐，按列全撞车**

```text
           col=0   col=1   col=2  ...  col=31
row=0  :  Bank 0  Bank 1  Bank 2  ...  Bank 31
row=1  :  Bank 0  Bank 1  Bank 2  ...  Bank 31
row=2  :  Bank 0  Bank 1  Bank 2  ...  Bank 31
  ...       ...     ...     ...          ...
row=31 :  Bank 0  Bank 1  Bank 2  ...  Bank 31
```

* **`PAD = 1`（跨度 `33`）**：$\text{Bank} = (\text{row} \times 33 + \text{col}) \bmod 32 = (\text{row} + \text{col}) \bmod 32$ —— **斜向错位，横竖都无冲突**

```text
           col=0   col=1   col=2  ...  col=30   col=31  | col=32 (PAD空位)
row=0  :  Bank 0  Bank 1  Bank 2  ...  Bank 30  Bank 31 | [Bank 0]
row=1  :  Bank 1  Bank 2  Bank 3  ...  Bank 31  Bank 0  | [Bank 1]
row=2  :  Bank 2  Bank 3  Bank 4  ...  Bank 0   Bank 1  | [Bank 2]
  ...       ...     ...     ...          ...      ...   |   ...
row=31 :  Bank 31 Bank 0  Bank 1  ...  Bank 29  Bank 30 | [Bank 31]
```

*(同理，`tile[64][64]` 不加 PAD 依然会在按列读时触发 32-way 冲突；改为 `tile[64][65]` 后因 `65 % 32 == 1`，相邻行照样斜移 1 个 Bank，连续 32 行按列读依然 0 冲突。)*

---

### 8. 硬件归属：Block、SM、Shared Memory 与多 Block 并发

1. **Shared Memory 是按 Block 共享的**：
   * 同一 Block 内的所有线程（如 `32×8 = 256` 线程）共用同一份 `tile`，通过 `__syncthreads()` 同步后就能跨 Warp 交换数据。
   * 不同 Block 之间的 Shared Memory **完全隔离**，生命周期与 Block 绑定。
2. **32 个 Bank 是按 SM 固定配备的（1 个 SM 对应 1 套 32 个 Bank）**：
   * 如果一块 GPU 有 $N$ 个 SM，则物理上一共有 $N \times 32$ 个 Bank；SM 0 与 SM 1 的 Shared Memory 完全独立、互不干扰。
   * 在所有现代 NVIDIA GPU（计算能力 2.0 及以上）中，每套 Shared Memory 固定为 **32 个 Bank × 4 字节字宽**，刚好与 **Warp = 32 线程**做到 1:1 满载匹配。
3. **同一个 SM 上调度多个 Block，会因为共用这 32 个 Bank 而“抢爆”吗？**
   * **不会，反而能提升吞吐（隐藏延迟）！**
   * **Bank Conflict 绝不会跨 Block 或跨 Warp 发生**，它只发生在**同一条指令周期内、同一个 Warp 的 32 个线程之间**。
   * 多个 Block 驻留在同一个 SM 上时，各自逻辑地址空间隔离，底层只是在**不同时钟周期分时轮流**使用这 32 个 Bank 通道：当 Block 0 卡在等 Global Memory（几百周期）或等 `__syncthreads()` 时，SM 调度器立刻切换让 Block 1、Block 2 来使用这 32 个通道，避免硬件空转。
   * 实际单个 SM 能驻留多少个 Block（Occupancy），受限于 4 项硬件资源上限（先满者为界）：**SM 最大线程数**（如 1536/2048，本例 256 线程/Block 最多放 6~8 个）、**SM 最大 Block 数**（如 16/32）、**Shared Memory 总容量**及**寄存器总数**。



