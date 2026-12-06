# CUDA 进阶专题：cuBLAS 与 cuBLASLt 底层选核与列主序技巧

> **前置基础**：句柄管理与方阵 `cublasSgemm` 入门见 [./README.md](./README.md)。本文聚焦生产级 GEMM 底层细节：非方阵行主序零拷贝映射、TF32 Tensor Core 模式、`cublasLtMatmul` 启发式选核与 Epilogue 融合，以及 StridedBatchedGemm。

---

## 1. 行主序零拷贝技巧的通用化（非方阵 + 转置）

核心原则：**行主序 $R \times C$ 矩阵在列主序视角下就是 $C \times R$ 的转置矩阵，其 `ld` 恒等于原行主序每行跨度**。

```
行主序 (C/PyTorch)                  列主序 (cuBLAS)
  A[M x K], stride=K    ====>       A^T[K x M], lda=K
  B[K x N], stride=N    ====>       B^T[N x K], ldb=N
  C[M x N] = op(A)op(B) ====>       C^T[N x M] = op(B)^T * op(A)^T, ldc=N
```

| 行主序目标 | cuBLAS `(m,n,k)` | 第 1 矩阵 / `transa` | 第 2 矩阵 / `transb` | `(lda,ldb,ldc)` |
|---|---|---|---|---|
| $C = A_{M\times K} B_{K\times N}$ | `(N, M, K)` | `B`, `OP_N` | `A`, `OP_N` | `(N, K, N)` |
| $C = A_{M\times K} B^T_{N\times K}$ | `(N, M, K)` | `B`, `OP_T` | `A`, `OP_N` | `(K, K, N)` |
| $C = A^T_{K\times M} B_{K\times N}$ | `(N, M, K)` | `B`, `OP_N` | `A`, `OP_T` | `(N, M, N)` |
| $C = A^T_{K\times M} B^T_{N\times K}$ | `(N, M, K)` | `B`, `OP_T` | `A`, `OP_T` | `(K, M, N)` |

---

## 2. TF32 Math Mode 与 Compute Type

Ampere（SM 80+）起，FP32 输入无需改动显存即可启用 **TF32（1S+8E+10M）** Tensor Core MMA，动态范围同 FP32、算力达 SIMT 的 4~8 倍：

| 标志 / ComputeType | 硬件路径 | 工程建议 |
|---|---|---|
| `CUBLAS_DEFAULT_MATH` | FP32 SIMT FMA | 23-bit 完整尾数，科学计算/梯度校验必选 |
| `CUBLAS_TF32_TENSOR_OP_MATH` | TF32 MMA + FP32 累加 | 旧版全局 `cublasSetMathMode` 开关，易污染同句柄其他调用 |
| `CUBLAS_COMPUTE_32F_FAST_TF32` | TF32 MMA + FP32 累加 | **推荐**：`cublasGemmEx` / `cublasLt` 单次显式控制 |

---

## 3. `cublasLtMatmul`：启发式选核、Workspace 与 Epilogue 融合

`cuBLASLt` 将矩阵布局、计算属性、后处理融合与算法搜索解耦：

```
[MatmulDesc: ComputeType + Epilogue(BIAS/RELU/GELU_AUX)]
[MatrixLayout: 可直接声明 CUBLASLT_ORDER_ROW 原生行主序!]
        │
        ▼
cublasLtMatmulAlgoGetHeuristic(pref: MaxWorkspaceBytes)
        │  返回 Top-K 候选算法 (Tile尺寸, Split-K, Stages, Swizzle)
        ▼
启动期实测 Top-K 并缓存 (M,N,K,dtype) -> 最优 cublasLtMatmulAlgo_t
        │
        ▼
cublasLtMatmul(..., workspace, workspaceSize, stream)
```

- **Workspace 决定 Split-K 选核**：若 `workspaceSize = 0`，所有需要归约缓冲的 Split-K 算法会被剪枝；在细长矩阵（小 $M$、大 $K$，如 LLM Decode）上提供 **32 MB Workspace** 可提速 2~5x。
- **Epilogue 零显存往返融合**：在寄存器写回全局内存前直接融合 `BIAS`、`RELU_BIAS`、`GELU_AUX`、`DRELU_BGRAD`，省去整张输出矩阵的二次读写。

```cpp
cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU_BIAS;
cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_bias, sizeof(d_bias));

size_t ws = 32 * 1024 * 1024;
cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
cublasLtMatmulHeuristicResult_t res[8]; int nFound = 0;
cublasLtMatmulAlgoGetHeuristic(ltH, opDesc, layA, layB, layC, layD, pref, 8, res, &nFound);
```

---

## 4. StridedBatchedGemm 与多头注意力映射

批量小矩阵乘（如 Attention 的 $Q K^T$，`batch = B * H`）若用循环调用 `cublasSgemm` 会产生严重 Launch 延迟且填不满 SM。`cublasGemmStridedBatchedEx` 用单次发射将 `batchIdx` 映射到 `blockIdx.z`，无需设备指针数组；更可通过令 **`strideB = 0`** 零拷贝广播共享权重 $B$。

---

## 5. Profiling 指标、工程坑与面试追问

- **NCU 核心指标**：检查 `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained` 验证是否真正进入 Tensor Core；若 DRAM% 高而 SM% 低，优先增大 Workspace 触发 Split-K。
- **工程坑**：① 指针或 `ld` 未按 **16 字节对齐**（FP16 需 8 倍数、FP32 需 4 倍数）会静默退化到慢速 SIMT 内核；② `AlgoGetHeuristic` 返回的 `res[0]` 只是静态成本预测，常慢于实测最优 `res[1..4]` 10%~30%；③ 多线程/多流绝不可共享同一 `cublasHandle_t` 和 Workspace。

### 面试深挖 Q&A
- **Q1：为何小 $M$（如 $M=16$）时 cuBLAS Tensor Core 利用率极低？**
  A：MMA/CTA Tile 存在最小维度（如 `64x64`），小 $M$ 导致大量零填充且算术强度跌破硬件脊点，退化为纯 Memory-Bound；需用 Split-K 补并行度或 W4A16 量化降访存。
- **Q2：`GemmBatchedEx` vs `GemmStridedBatchedEx` 如何选？**
  A：显存等距排布一律用 `StridedBatched`（零指针数组构造开销）；仅非连续分散矩阵（如 Paged 缓冲）用指针数组版。
- **Q3：为何开启 TF32 后有限差分 `gradcheck` 常失败？**
  A：TF32 将尾数截断至 10-bit（单次相对误差 $\sim 10^{-3}$），数值敏感场景须显式关闭 `allow_tf32`。

---

**关联学习**：[Day 06 Tiled MatMul](../day06_tiled_matmul/README.md) · [Day 26 AMP](../day26_amp_training/README.md) · [Day 83 CUTLASS](../day83_cutlass/README.md) · [Day 91 Tensor Core WMMA](../day91_tensor_core_wmma/README.md)
