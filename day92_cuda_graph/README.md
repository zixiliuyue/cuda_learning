# Day 92: CUDA Graph 捕获与重放 — 消除小 Kernel 启动开销

> 🚀 补足 LLM 推理（Decode 阶段）与 PyTorch 推理加速最常用的系统级优化：**用 CUDA Graph 把几十个微秒级小 Kernel 合并为 1 次发射**。

## 学习目标

1. **理解** 为什么在计算量很小的 Decode 阶段 GPU 利用率低（CPU Launch Overhead 瓶颈）
2. **掌握** `cudaStreamBeginCapture` → `cudaStreamEndCapture` → `cudaGraphInstantiate` → `cudaGraphLaunch` 全流程
3. **认识** CUDA Graph 捕获的工程约束（静态显存地址、禁止同步、动态 Shape 分桶 Bucketing）

---

## 核心概念

```text
传统发射：  CPU: [Launch K1] [Launch K2] ... [Launch K80]   ← 每次都有几微秒驱动开销
            GPU:   [K1]空闲    [K2]空闲 ...    [K80]

CUDA Graph：CPU: [Launch Graph] ──────────────────────────▶ 1 次提交整张有向无环图
            GPU:   [K1][K2][K3]...[K80]                     ← Kernel 间隙接近零空泡
```

### 捕获期间三大禁区
1. **禁止动态分配/释放显存**：`cudaMalloc` / `cudaFree` 会破坏图结构，必须预先分配好静态池。
2. **禁止 Host-Device 同步**：捕获期间不能调 `cudaDeviceSynchronize()` 或同步 `cudaMemcpy()`（因为真正执行发生在之后的 `cudaGraphLaunch`）。
3. **输入 Shape 变化怎么办**：实际推理引擎（如 vLLM、TensorRT-LLM）通常按常见 Batch Size 建多张图（`[1, 2, 4, 8, 16, 32]` 分桶 + Padding）。

---

## 编译与运行

```bash
cd day92_cuda_graph
bash build.sh
./build/cuda_graph
```

## 验收标准

1. 程序输出传统发射与 CUDA Graph 发射的平均耗时对比，且两者计算结果误差 `< 1e-5` 校验通过。
2. 你能解释为什么在大模型 Decode 阶段开启 CUDA Graph 收益最大，而在大矩阵 Prefill 阶段收益不明显。

---

## 图解与交互演示

> 🎬 **交互式演示 PPT**：[打开 Day 92 CUDA Graph 捕获与重放时间轴对比](assets/day92_cuda_graph_slides.html)（对比传统循环 CPU Launch Bound 与单次 `cudaGraphLaunch` 重放）。

