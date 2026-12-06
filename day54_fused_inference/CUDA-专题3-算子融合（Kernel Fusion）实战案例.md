# CUDA 进阶专题 3：算子融合（Kernel Fusion）实战案例

> 系列导航：[核心概念问答总结](../day02_vector_add/CUDA-GPU架构核心概念问答总结.md) · [专题 1：共享内存与银行冲突](../day04_matrix_transpose/CUDA-专题1-共享内存与银行冲突（Bank%20Conflict）.md) · [专题 2：双缓冲流水线](../day91_tensor_core_wmma/CUDA-专题2-双缓冲流水线实战（CUDA与Ascend%20C）.md) · **专题 3：算子融合（本篇 · Day 54）**  
> 整理日期：2026-12-06

---

## 一、第一性原理：为什么算子融合能直接快 2× ~ 10×？

现代 GPU 的**算力增长速度远超显存带宽增长速度**（这就是著名的“内存墙 Memory Wall”）。衡量一个算子是否受限于访存，看 Roofline 模型的核心指标——**算术强度（Arithmetic Intensity）**：

$$\text{算术强度 } I = \frac{\text{总浮点运算数 (FLOPs)}}{\text{总全局显存读写字节数 (Bytes)}}$$

- 像 RTX 5060 Ti / A100 / H100 的 FP16 算力与显存带宽比值（拐点）高达 **150~300 FLOPs/Byte**；
- 而 `Add`、`GELU`、`SiLU`、`LayerNorm`、`RMSNorm`、`Softmax`、`RoPE`、`Dropout` 等算子的算术强度只有 **0.25 ~ 4 FLOPs/Byte**——它们是彻头彻尾的 **Memory-Bound（访存受限）** 算子！

**拆开执行 vs 融合执行的本质区别**：

```text
❌ 拆开执行（3 个独立 Kernel）：
   HBM --读--> [Kernel 1: Add] --写回HBM--> [Kernel 2: Norm] --写回HBM--> [Kernel 3: Act] --写回HBM
   痛点：中间张量反复落地 HBM + 3 次 CPU Kernel Launch 开销 + 额外显存占用

✅ 算子融合（1 个 Fused Kernel）：
   HBM --读一次--> [ 寄存器 / 片上 SMEM 内一口气做完 Add → Norm → Act ] --写一次--> HBM
   收益：全局访存量直接砍掉 50%~80%，吞吐成倍暴涨！
```

---

## 二、算子融合的三大经典层级

| 融合层级 | 典型大模型案例 | 关键技术 | 典型加速比 |
| :--- | :--- | :--- | :---: |
| **1. Elementwise 链式融合** | `SwiGLU (SiLU(gate) * up)`、`Bias + GELU + Dropout` | 逐元素零通信 + **`float4` 向量化 128-bit 访存** | **2× ~ 3.5×** |
| **2. Reduction + Elementwise 融合** | `Residual Add + RMSNorm / LayerNorm`、`Scale + Mask + Softmax` | **Block-per-Row + Warp Shuffle (`__shfl_down_sync`)** 单趟/少趟规约 | **2× ~ 5×** |
| **3. GEMM / Attention 深度融合** | `Linear + Bias + GELU`（Epilogue 融合）、**FlashAttention**、**PagedAttention** | **Tiling + Online Softmax**，把 $O(N^2)$ 中间注意力矩阵锁死在片上 | **3× ~ 10× + 显存大幅下降** |

---

## 三、实战案例 1（Elementwise 级）：SwiGLU + `float4` 向量化融合

在 LLaMA / Qwen / DeepSeek 的 FFN 层中，`out = SiLU(gate) * up`（其中 $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$）是超高频操作：
- **拆开写**：`SiLU(gate)` 读 1 次 + 写 1 次，`* up` 读 2 次 + 写 1 次 → 共 **5 次** 显存读写；
- **融合写**：一次读入 `gate` 和 `up`，寄存器里算完直接写 `out` → 共 **3 次** 显存读写（显存流量立省 **40%**），再配合 `float4` 一次搬运 16 字节，带宽吃满。

```cpp
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + __expf(-x));
}

// 使用 float4 向量化融合 SwiGLU：每个线程一次处理 4 个 float（16 字节对齐）
__global__ void fused_swiglu_vec4(const float4* __restrict__ gate,
                                  const float4* __restrict__ up,
                                  float4* __restrict__ out,
                                  int n_vec4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_vec4) {
        float4 g = gate[idx];
        float4 u = up[idx];
        float4 r;
        r.x = silu(g.x) * u.x;
        r.y = silu(g.y) * u.y;
        r.z = silu(g.z) * u.z;
        r.w = silu(g.w) * u.w;
        out[idx] = r;
    }
}
```

> **工程细节**：生产代码中需补一段标量尾部循环处理 `N % 4 != 0` 的余数元素，并确认指针满足 16 字节对齐（详见本仓库 `day93_ai_code_review_lab`）。

---

## 四、实战案例 2（Reduction 级）：Fused Residual Add + RMSNorm

Transformer 每个 Decoder Layer 都有两次 `x = x + residual; y = RMSNorm(x) * weight`：
- **拆开写**（`Add` + 算平方和 + 归一化）：通常 6N ~ 8N 字节 HBM 读写 + 2~3 次 Kernel Launch；
- **融合为 1 个 Kernel**：每个 Block 处理 1 行（`hidden_size = D`），在寄存器和共享内存里一口气完成残差相加、Warp Shuffle 规约求均方根与归一化，流量压到 **3N ~ 4N**。

### 4.1 原生 CUDA C++ 版本（Warp Shuffle 规约）

```cpp
__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void fused_residual_rmsnorm(const float* __restrict__ x,
                                       const float* __restrict__ residual,
                                       const float* __restrict__ weight,
                                       float* __restrict__ out,
                                       float* __restrict__ updated_residual,
                                       int D, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* x_row = x + row * D;
    const float* r_row = residual + row * D;
    float* out_row     = out + row * D;
    float* ur_row      = updated_residual + row * D;

    // 1. 一次读取 x 和 residual，顺手完成残差更新 + 平方和累加
    float local_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x_row[i] + r_row[i];
        ur_row[i] = v;      // 写回更新后的残差流供下一层使用
        local_sq += v * v;  // 留在寄存器累加
    }

    // 2. Warp 内洗牌规约 -> 跨 Warp 经 Shared Memory 汇总
    local_sq = warp_reduce_sum(local_sq);
    __shared__ float warp_sums[32];
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) warp_sums[wid] = local_sq;
    __syncthreads();

    int num_warps = (blockDim.x + 31) / 32;
    float total_sq = (tid < num_warps) ? warp_sums[tid] : 0.0f;
    if (wid == 0) total_sq = warp_reduce_sum(total_sq);

    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total_sq / D + eps);
    __syncthreads();

    // 3. 归一化并乘可学习权重（若 D 较小，可用共享内存缓存 v，连 ur_row 都不必再读一次！）
    for (int i = tid; i < D; i += blockDim.x) {
        out_row[i] = ur_row[i] * inv_rms * weight[i];
    }
}
```

### 4.2 对照：用 Triton 写同一个融合算子有多简洁？

在工业界，这类融合算子越来越多用 **Triton** 编写——不需要手写 Warp Shuffle、Shared Memory 和 `__syncthreads()`，编译器自动生成高度优化的 PTX：

```python
@triton.jit
def fused_residual_rmsnorm_triton(X, R, W, OUT, UR, stride, D: tl.constexpr, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D

    # 一次加载整行进片上寄存器，全程不落盘！
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    v = x + r
    tl.store(UR + row * stride + cols, v, mask=mask)

    inv_rms = tl.rsqrt(tl.sum(v * v, axis=0) / D + eps)
    tl.store(OUT + row * stride + cols, v * inv_rms * w, mask=mask)
```

---

## 五、实战案例 3（深度融合巅峰）：FlashAttention 与 GEMM Epilogue

### 5.1 FlashAttention：把 5 个算子融成 1 个，消灭 $O(N^2)$ 显存墙

标准 Attention 执行路径：
1. $S = QK^T / \sqrt{d}$ → **写出 $N \times N$ 矩阵到 HBM**；
2. $S \leftarrow \text{Mask}(S)$ → 读 $N^2$、写 $N^2$；
3. $P = \text{Softmax}(S)$ → 读 $N^2$、写 $N^2$；
4. $O = P \cdot V$ → 读 $N^2$、写 $N \cdot d$。

当序列长度 $N = 8192$ 时，$N \times N$ 矩阵远超显存带宽承载能力。**FlashAttention** 用两大核心技术将这 4~5 个算子彻底融合进 **1 个 Kernel**：
1. **Tiling（分块）**：外层按 $Q$ 分块、内层流式遍历 $K/V$ 分块，把小块放进 SMEM；
2. **Online Softmax（在线增量修正）**：不用等整行 $S$ 全部算完才求 `max` 和 `sum`，而是边遍历 $K_j, V_j$ 分块、边动态维护当前最大值 $m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}})$，并用缩放系数 $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$ 实时修正旧的累加输出 $O$。

**结果**：中间分数矩阵 $S$ 和概率矩阵 $P$ **从未写入过一次 HBM**，显存复杂度从 $O(N^2)$ 骤降至 $O(N)$，推理与训练端到端提速 2×~5×！

### 5.2 GEMM Epilogue 融合（`Linear + Bias + GELU`）

在手写或使用 CUTLASS / cuBLASLt 做矩阵乘 $C = A \times B$ 时，结果 $C$ 在写回全局显存前的最后一刹那，正躺在每个线程的**累加寄存器（Accumulator Registers）**里。
- 顺手在写回前直接做 `+ bias[col]` 和 `gelu(val)`（即 **Epilogue 融合**），就能**零额外显存读写**地消灭后面 2 个独立 Kernel！

---

## 六、工程选型指南 & 算子融合的 4 大反模式

### 6.1 工业界落地优先级（从省力到极限）

1. **首选：`torch.compile`（TorchInductor）** —— 一行代码自动融合绝大多数 Elementwise 与简单 Reduction，80%~95% 极限性能，零维护成本；
2. **主力：Triton** —— 当自动编译覆盖不到（自定义 Softmax/LayerNorm、Fused MLP、FlashAttention 变体），用几十行 Python 即可写出接近手写 CUDA 的融合算子；
3. **王牌：手写 CUDA C++ / CUTLASS** —— 面向极致延迟（如 LLM Decode 阶段的 PagedAttention、自定义量化反量化反解 W4A16 GEMV、Tensor Core + `cp.async`/TMA 极限压榨）。

### 6.2 什么时候【不要】盲目融合？（常见反模式）

| 反模式 | 为什么反而变慢？ | 正确应对 |
| :--- | :--- | :--- |
| **1. 过度融合导致寄存器爆炸** | 单个 Kernel 塞进太多状态，单线程寄存器超标触发 **Register Spilling**（溢出到 Local Memory，实质退化为全局显存读写）且 Occupancy 骤降 | 用 `nvcc --ptxas-options=-v` 看每线程寄存器数，必要时拆成 2 个清爽 Kernel |
| **2. 硬融破坏官方极速 GEMM** | 为了省一次 Bias+GELU 访存，放弃 cuBLAS 自己写了一个算力只有 40% 的手写 GEMM，得不偿失 | 使用 **cuBLASLt Epilogue** 或 **CUTLASS Epilogue** 在顶级 GEMM 上挂融合尾巴 |
| **3. 跨 Block 全局同步强融** | 前后算子数据依赖跨越不同 Block（如全局排序接矩阵乘），在 GPU 内没有廉价的全局同步机制 | 保持两个独立 Kernel，或用 CUDA Graph 消除中间启动开销 |
| **4. 盲目融合 Compute-Bound 算子** | 两个本身就已经吃满 Tensor Core 算力的超大矩阵乘，访存本来就不是瓶颈 | 先用 Nsight Compute 看 Roofline，**只融 Memory-Bound 算子** |

---

> **本仓库配套实操**：
> - Header-only 融合基础算子：[common/cuda_kernels/README.md](../common/cuda_kernels/README.md)（Softmax / LayerNorm / GELU / Dropout）
> - 原生 CUDA Attention 融合：[day31_flash_attention](../day31_flash_attention/README.md) · [day94_paged_attention_cuda](../day94_paged_attention_cuda/README.md)
> - 本目录推理融合实战：[本目录 README（Fused QKV / Fused LayerNorm+Residual）](./README.md)
> - Triton 融合全家桶：[day43_triton_fused](../day43_triton_fused/README.md) · [day44_triton_flash_attn](../day44_triton_flash_attn/README.md) · [day45_triton_fused_mlp](../day45_triton_fused_mlp/README.md)
