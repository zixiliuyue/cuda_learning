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


