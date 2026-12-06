# CUDA 进阶专题：稀疏矩阵格式全景与 2:4 结构化稀疏

> 本专题是 [Day 32 README](./README.md) 的算法底层与硬件稀疏计算延伸。基础 CSR 三数组定义及 cuSPARSE Generic API 7 步调用流程请直接参阅主教程；下文深入主流稀疏存储格式的访存权衡、SpMV 负载均衡算法（CSR-Vector / Merge-based SpMV），以及 NVIDIA **2:4 细粒度结构化稀疏**在 Sparse Tensor Core 上的 2× 硬件加速机理。
>
> **关联天数**：[Day 63 模型剪枝](../day63_pruning/README.md) · [Day 91 Tensor Core WMMA](../day91_tensor_core_wmma/README.md)

---

## 1. 稀疏矩阵存储格式全景对比：空间压缩 vs 合并访存

稀疏计算本质上是极端的 **Memory-Bound** 负载（SpMV 每读入 1 个非零元至少消耗 12 Bytes：`val(4B)+col(4B)+x[col](4B)`，仅做 2 FLOPs，算术强度 $\le 0.17\text{ FLOP/B}$）。因此，稀疏格式的优劣核心取决于两点：**元数据开销**与**GPU 合并访存（Coalescing）友好度**。

| 存储格式 | 数据结构 | 存储占用 (FP32 + INT32) | 合并访存度 | 不规则行长适应性 | 典型适用场景 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **COO** | `(row[], col[], val[])` | $12 \cdot \text{nnz}$ | 写 $y$ 需原子加，差 | 极好 | 矩阵构建阶段、格式中转 |
| **CSR** | `(row_ptr[], col[], val[])` | $8 \cdot \text{nnz} + 4(M+1)$ | 视算法而定（中） | 极好 | 通用科学计算、图计算、cuSPARSE 默认 |
| **CSC** | `(col_ptr[], row[], val[])` | $8 \cdot \text{nnz} + 4(N+1)$ | 适合 $A^\top x$ | 极好 | 列切片、直接求解器（LU/QR 分解） |
| **ELLPACK** | 定宽 $M \times K_{\max}$ 列优先补零 | $8 M K_{\max}$ | **极佳（100% 合并）** | **极差**（单长行导致内存爆炸） | 结构化网格 PDE、行非零数极均匀 |
| **SELL-C-$\sigma$** | 每 $C$ 行按行长排序分片做局部 ELL | 略大于 $8 \cdot \text{nnz}$ | **极佳** | 好（$\sigma$ 窗口局部排序抑填充） | CPU/GPU 高性能有限元 SpMV |
| **BSR** | $b\times b$ 稠密小块构成的 CSR | $4\cdot\text{nnz} + 4\frac{\text{nnz}}{b^2} + 4(\frac{M}{b}+1)$ | **极佳**（可调用 Tensor Core） | 仅适合块稀疏 | 多物理场耦合、Block-Sparse Attention |

> **关键洞察**：非结构化 CSR 对右乘向量 `x[col_idx[k]]` 的间接寻址（Gather）破坏了空间局部性，实际性能高度依赖 **L1/L2 Cache 命中率**（配合 RCM / Cuthill-McKee 图重排序可大幅压缩矩阵带宽，提升 `x` 的缓存命中）。

---

## 2. SpMV 负载不均治理：从 CSR-Scalar 到 Merge-Based SpMV

自然界与互联网的图矩阵（如社交网络邻接矩阵）普遍服从**幂律分布（Power-Law）**：99% 的行只有 5 个非零元，但少数“超级节点（Super-node）”单行就有 10 万个非零元。这让简单的 SpMV 映射瞬间崩溃：

### 2.1 三代 GPU CSR-SpMV 调度策略演进

1. **CSR-Scalar（每线程处理 1 行）**：
   - 致命缺陷：同一 Warp 内 32 个线程各自跳去读取相距甚远的 `row_ptr[i]`，**完全非合并访存**；更惨的是只要 Warp 里有 1 个线程分到超长行，其余 31 个线程全程干等（严重长尾发散）。
2. **CSR-Vector（每 Warp 或 Sub-warp 处理 1 行）**：
   - 让同一 Warp（或 4/8/16 线程组）协作遍历同一行的连续 `col_idx`/`values`，瞬间恢复 **100% 合并访存**，末尾用 `__shfl_down_sync` 极速归约：
   ```cpp
   // CSR-Vector (每 Warp 负责 1 行) 核心片段
   __global__ void spmv_csr_warp(int M, const int* row_ptr, const int* col_idx,
                                 const float* vals, const float* x, float* y) {
       int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
       int lane    = threadIdx.x & 31;
       if (warp_id >= M) return;

       float sum = 0.0f;
       for (int k = row_ptr[warp_id] + lane; k < row_ptr[warp_id + 1]; k += 32) {
           sum += vals[k] * __ldg(&x[col_idx[k]]);
       }
       #pragma unroll
       for (int offset = 16; offset > 0; offset >>= 1)
           sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
       if (lane == 0) y[warp_id] = sum;
   }
   ```
   - 残留痛点：若矩阵大量行只有 2~3 个非零元，一个 32 线程的 Warp 有 90% 的 Lane 在空转；若出现 10 万非零元的超级行，单个 Warp 仍会成为全卡长尾瓶颈。
3. **Merge-Based SpMV（Merrill & Garland，cuSPARSE 核心算法之一）**：
   - 彻底打破“按行分配线程”的思维定势，将 **行号序列 $[0, M)$** 与 **非零元序列 $[0, \text{nnz})$** 视作两个有序数组，合并成一条总长为 $M + \text{nnz}$ 的二维网格路径（向右走一步=消费 1 个非零元，向下走一步=换行写回 $y$）：
   ```text
            非零元下标 k (0 ────────────► nnz)
     行号 i  0 ┌───┬───┬───┬───┬───┐
      (0..M) │ ──┘   \   \   \     │   每个线程块用 O(log(M+nnz)) 二分搜索
             │        └───\───\    │   在对角线上精确切分出等长路径片段:
             │             └───\───│   工作量严格均等 = (M + nnz) / NumBlocks!
           M └─────────────────┴───┘
   ```
   - **绝对优势**：无论行长如何极端倾斜（哪怕 99% 的非零元全集中在第 0 行！），每个线程分摊到的计算量**数学上严格相等**，零负载不均、零预处理成本（无需事先统计行长分布）。

---

## 3. NVIDIA 2:4 细粒度结构化稀疏与 Sparse Tensor Core

传统非结构化稀疏（如 CSR）在深度学习推理中面临尴尬困境：必须剪枝到 **90% 以上稀疏度**，省下来的计算才能抵消间接寻址与非合并访存的开销——而 90% 剪枝早已让模型精度崩盘。

自 **Ampere (`sm_80`)** 起，NVIDIA 在硬件层面引入了 **2:4 Fine-Grained Structured Sparsity（2:4 细粒度结构化稀疏）**，实现了**仅需 50% 稀疏度就能兑现接近 2× Tensor Core 峰值算力与显存带宽节省**的工程平衡：

### 3.1 2:4 格式编码与精确存储账本
- **硬件硬约束**：沿 GEMM 缩约维度 $K$，每连续 **4 个元素中至多保留 2 个非零元素**（强制 50% 稀疏度）。
- **压缩存储结构**：
  - **压缩数据区**：仅存 2 个非零元（体积严格减半 50%）。
  - **2-bit 索引 Metadata**：4 个位置选 2 个非零元，每个非零元只需 **2-bit** 记录它在 4 元组中的原始下标（`00/01/10/11`），每 4 元素共占 **4 bits**。
  - **总存储占比**：以 FP16（16 bit）为例，原 4 元素占 $64\text{ bits}$，压缩后占 $2 \times 16 + 4 = 36\text{ bits}$，**总显存降至稠密的 56.25%**（FP8 下为 $2\times 8 + 4 = 20 / 32 = 62.5\%$）。

### 3.2 Sparse Tensor Core 硬件微架构执行路径
```text
 稀疏矩阵 A (压缩后 2 元)       2-bit Metadata 索引         稠密矩阵 B (完整 4 元)
 ┌───────┬───────┐              ┌────┬────┐              ┌────┬────┬────┬────┐
 │  a0   │  a3   │              │ 00 │ 11 │              │ b0 │ b1 │ b2 │ b3 │
 └───┬───┴───┬───┘              └─┬──┴──┬─┘              └─┬──┴────┴────┴──┬─┘
     │       │                    └──┬──┘                  │ (硬件 4:2 Mux)│
     │       │                       ▼                     ▼               ▼
     │       │             ┌───────────────────┐       ┌───────┐       ┌───────┐
     │       │             │  4:2 Multiplexer  ├──────►│  b0   │       │  b3   │
     │       │             └───────────────────┘       └───┬───┘       └───┬───┘
     ▼       ▼                                             ▼               ▼
    ┌─────────────────────────────────────────────────────────────────────────┐
    │       Tensor Core MMA 乘加阵列 (相同周期内等效完成 2x K 维度的点积!)       │
    └─────────────────────────────────────────────────────────────────────────┘
```
硬件多路选择器（4:2 Multiplexer）直接驻留在 Tensor Core 内部，根据 Metadata 自动跳过零元对应的 $B$ 列，**不消耗任何 SM 通用指令或额外周期**，因此 `mma.sp` 指令单拍就能吞吐双倍等效的 $K$ 维度（如 `m16n8k32` 替代稠密的 `m16n8k16`），理论算力精准翻倍！

### 3.3 **cuSPARSELt** vs cuSPARSE 的本质分工
- **`cuSPARSE`**：面向科学计算/图计算的**高稀疏度（>90%）非结构化/块稀疏**（CSR/COO/BSR，主攻 SpMV / SpMM）。
- **`cuSPARSELt`**：专攻深度学习 **2:4 结构化稀疏 GEMM**（`cusparseLtMatmul`），完整工作流为：
  1. `cusparseLtSpMMAPrune`（在 GPU 端自动按幅值把权重裁剪成合法 2:4 模式）→
  2. `cusparseLtSpMMACompress`（离线一次性打包压缩数据 + 2-bit Metadata）→
  3. `cusparseLtMatmulSearch`（自动搜索最优 Tile/Split-K 算子内核）→
  4. `cusparseLtMatmul`（在线推理享受最高 1.6~1.9× 实测加速）。

---

## 4. 高频面试追问

1. **Q：如何定量评价一个 SpMV Kernel 的有效显存带宽是否已逼近硬件极限？**
   - **A**：对于 FP32 + INT32 的 CSR SpMV，最乐观（假设向量 `x` 100% 命中缓存、全矩阵仅冷读一次）的下界流量为：读 `values`(4B·nnz) + 读 `col_idx`(4B·nnz) + 读 `row_ptr`(4B·(M+1)) + 读 `x`(4B·N) + 写 `y`(4B·M)，即 $B_{\min} = 8\cdot\text{nnz} + 4(2M + N + 1)$ Bytes；若 `x` 随机不命中则每非零元多读 4B（甚至一整条 32B L2 Sector）。用实测总字节除以 Kernel 耗时并与硬件峰值带宽比对，若达到 75%~85% 即已接近物理天花板。
2. **Q：2:4 稀疏虽然在 Tensor Core 上有 2× 峰值算力，为什么在 LLM 推理的 Decode 阶段（Batch=1，即 GEMV）实测加速比远不到 2×？**
   - **A**：因为 Batch=1 的线性层是**极度显存带宽受限（Memory-Bound）**而非算力受限！此时决定速度的不是 2× 算力，而是**权重体积缩减比**——FP16 2:4 压缩后权重+Metadata 占原体积的 **56.25%**，因此理论带宽加速上限为 $1 / 0.5625 \approx \mathbf{1.77\times}$（实测约 1.4~1.6×）。只有在 **Prefill 或大 Batch（Compute-Bound）** 阶段才能逼近 1.8~2.0× 的算力红利。
3. **Q：直接把预训练模型按 2:4 剪枝精度掉太多怎么办？NVIDIA 官方推荐的训练范式是什么？**
   - **A**：采用 **ASP（Automatic Sparsity）三步法**：① 正常稠密预训练收敛；② 逐 4 元组保留绝对值最大的 2 个权重、其余置零并固定 2:4 掩码；③ **按原学习率调度重训/微调一小段 Epoch**，让剩余 50% 权重重新吸收被剪掉的表示容量，多数视觉与 NLP/LLM 模型几乎可实现零精度损失。
