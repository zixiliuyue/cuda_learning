# CUDA 进阶专题：常量广播缓存与纹理 2D 空间局部性剖析

> **本篇定位**：[Day 11 README](./README.md) 已经演示了 `__constant__` 查找表（LUT）与 `cudaMemcpyToSymbol` 的基础用法；本专题深入常量缓存（IMC / Uniform Datapath）在**统一索引 vs 发散索引**下的周期级硬件行为、纹理内存（`cudaArray`）的 **2D Z-Order 空间局部性与固定功能硬件单元**，并站在现代统一 L1/Tex 缓存架构视角给出清晰的工程选型决策矩阵。  
> **关联阅读**：[Day 11 README](./README.md) · [Day 07 L1/L2 缓存与 `__ldg()`](../day07_coalesced_access/CUDA-进阶专题-L1-L2缓存行与32B扇区访存剖析.md) · [Day 15 图像滤波卷积](../day15_image_filter/README.md)

---

## 一、常量内存（Constant Memory）的硬件真相：Uniform 极速通道 vs 发散重放悬崖

虽然总容量仅有 **64 KB**（逻辑空间，物理驻留在 DRAM 中，由每个 SM 专用的 **L1 Constant Cache / IMC** 缓存），常量内存却隐藏在几乎每一个 CUDA Kernel 中——**所有 Kernel 函数参数默认就存放在常量银行 `c[0x0]` 中**，而用户定义的 `__constant__` 数组通常位于 `c[0x2]` / `c[0x3]`。

### 1.1 Turing+ Uniform Datapath 与广播红利

从 Turing（`sm_75`）到 Blackwell（`sm_120`），每个 SM Sub-Partition 配备了**统一数据通路（Uniform Datapath）与统一寄存器（`UR0~UR63`）**。当一个 Warp 内所有 32 个线程读取**同一个常量地址**（例如卷积核系数 `c_filter[k]`、矩阵维度 `M/N/K`、共享缩放因子）时：
- 编译器生成 **`ULDC` / `LDC`** 指令，单周期直接从常量缓存广播给全 Warp，**甚至无需占用普通矢量寄存器 `R` 即可作为 `FFMA` 的直接源操作数（Constant Bank Operand）**！

### 1.2 发散索引（Divergent Indexing）的性能悬崖

如果同一 Warp 内的 32 个线程按**各自不同的动态下标**读取常量内存（例如 [Day 11 README](./README.md) 中每个线程查随机 `c_lut[idx]`）：

```text
假设 Warp 内 32 线程访问 K 个互不相同的常量地址：
  K = 1  (统一地址):  [ 广播 1 次 ]                        ──► 耗时 1 周期（理论极限！）
  K = 4  (4 个地址):  [ 取址1 ][ 取址2 ][ 取址3 ][ 取址4 ]  ──► 串行重放 4 周期（吞吐降至 1/4）
  K = 32 (全不相同):  [ 取址1 ][ 取址2 ] ... [ 取址32 ]     ──► 串行重放 32 周期（暴跌 32 倍！）
```

> **反直觉结论**：面对**线程间随机下标查表（Random LUT）**，`__constant__` 不仅不能提速，反而可能因为串行重放而**比普通 Global Memory + `__ldg()` 更慢**！常量内存只为**Warp 统一索引（Uniform Access）**而生。

---

## 二、纹理内存（Texture Memory）：2D Z-Order 空间局部性与硬件固定管线

在图像卷积（[Day 15](../day15_image_filter/README.md)）、光线追踪、物理网格插值中，线程访问呈 **2D/3D 邻域模式**——既要读左右邻居 `(x±1, y)`，又要读上下邻居 `(x, y±1)`。

### 2.1 为什么普通行优先数组在 2D 邻域下缓存不友好？

```text
【普通行优先线性内存 (Linear Pitch)】        【cudaArray 块线性 / Z-Order (Morton) 布局】
  行 0: [00][01][02][03] ... (跨 4KB)         ┌────┬────┬────┬────┐
  行 1: [10][11][12][13] ...                  │ 00 │ 01 │ 04 │ 05 │  ← 上下左右 2D 邻域全部
  ▲                                           ├────┼────┼────┼────┤    紧密落在同一个 128B
  └─ (x,y) 与 (x,y+1) 地址相隔数 KB，          │ 02 │ 03 │ 06 │ 07 │    缓存行 / 32B 扇区内！
     极易把彼此从 L1 挤出（Conflict Miss）     └────┴────┴────┴────┘
```

通过 `cudaMallocArray` 分配的底层存储采用**硬件不透明的 Block-Linear（类 Morton Z-Order 曲线）排列**，把 2D 空间上相邻的像素压缩到同一缓存行内，大幅降低垂直方向访问的缓存未命中率。

### 2.2 真正无可替代的硬件固定功能单元（Fixed-Function Hardware）

纹理单元（Texture Unit / TMU）在 SM 之外附带了专用硬件电路，以下能力**几乎零 ALU 指令开销**：
1. **免费越界边界处理**：硬件原生支持 `cudaAddressModeClamp`（钳位边缘像素）、`cudaAddressModeBorder`（越界返回 0）、`cudaAddressModeWrap`/`Mirror`（周期平铺），彻底消除 Kernel 中拖慢分支的 `if (x < 0 || x >= W)` 判断！
2. **硬件双线性 / 三线性插值（`cudaFilterModeLinear`）**：单条 `tex2D<float>(texObj, u, v)` 自动完成 4 个邻近像素（3D 为 8 个）的加权插值，省去十余条 `FFMA` 指令。
   - **精度红线警告**：硬件插值权重仅采用 **9-bit 整数定点精度（1/256 步进）**！图像缩放、光流、渲染完全够用，但高精度科学计算或对梯度敏感的神经网络算子严禁直接使用硬件线性插值。

### 现代 Bindless API 范式：`cudaTextureObject_t`

老式全局纹理引用（`texture<float, 2>`）已于 **CUDA 12 正式彻底移除**，现代代码统一使用可作为 Kernel 参数传递的 `cudaTextureObject_t`：

```cpp
// 1. 绑定底层资源（cudaArray 支持 2D 块线性局部性与硬件滤波）
cudaResourceDesc resDesc = {};
resDesc.resType = cudaResourceTypeArray;
resDesc.res.array.array = cuArray;

// 2. 配置硬件寻址与滤波行为
cudaTextureDesc texDesc = {};
texDesc.addressMode[0] = cudaAddressModeClamp;   // X 方向越界自动钳位
texDesc.addressMode[1] = cudaAddressModeClamp;   // Y 方向越界自动钳位
texDesc.filterMode     = cudaFilterModeLinear;   // 启用硬件双线性插值（需 cudaReadModeElementType/NormalizedFloat）
texDesc.readMode       = cudaReadModeElementType;
texDesc.normalizedCoords = 0;                    // 使用非归一化像素坐标

cudaTextureObject_t texObj = 0;
cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);

// 3. Kernel 中直接零分支采样：float val = tex2D<float>(texObj, x + 0.5f, y + 0.5f);
```

---

## 三、现代统一 L1/Tex 架构下的选型决策矩阵（`sm_70+`）

自 Volta 起，GPU 将 L1 Data Cache 与 Texture Cache 融合为统一的片上 SRAM，普通全局内存加 `const __restrict__` / `__ldg()` 也能享受高带宽缓存（见 [Day 07 专题](../day07_coalesced_access/CUDA-进阶专题-L1-L2缓存行与32B扇区访存剖析.md)）。因此，现代 CUDA 工程的理性选型标准如下：

| 数据特征与访问模式 | 推荐存储方案 | 核心理由 |
| :--- | :--- | :--- |
| **$\le 64\text{ KB}$ 只读，且全 Warp 读同一地址**（卷积核、物理常数、超参数） | **`__constant__`** | 触发 `ULDC` 统一通路广播，不占普通寄存器，零 L1 数据缓存污染 |
| **只读查找表，但同 Warp 线程读不同随机下标**（Embedding、稀疏 LUT） | **Global + `const __restrict__` (`__ldg`)** | 避免常量内存串行重放灾难；利用大 L2/L1 缓存吞吐 |
| **2D/3D 图像/体素邻域，需要越界钳位或双/三线性插值**（WarpAffine、Resize、渲染） | **`cudaTextureObject_t` + `cudaArray`** | 吃满 Z-Order 2D 局部性 + 免费硬件边界处理与插值管线 |
| **规则 2D 矩阵/大滑动窗口，每个元素被块内高频复用**（GEMM、大核卷积） | **Global → Shared Memory Tiling** | 显式可控的片上 SRAM 复用，吞吐远超任何缓存路径（见 [Day 06](../day06_tiled_matmul/CUDA-专题-GEMM性能优化七重境界.md)） |

---

## 四、`ncu` 缓存命中排查命令

验证常量缓存是否命中或发生严重发散重放、纹理路径是否饱和：

```bash
ncu --metrics \
  l1tex__t_sector_hit_rate.pct,\
  smsp__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active,\
  smsp__sass_inst_executed_op_ldc.sum \
  ./constant_texture
```

若观察到 `ldc`（常量加载指令）数量不多但 LSU 管线停顿（`Stall IMC Miss` / `Stall Constant`）偏高，通常是 Warp 内常量索引发散所致，立即改为 `const __restrict__` 全局内存读取即可回升性能。
