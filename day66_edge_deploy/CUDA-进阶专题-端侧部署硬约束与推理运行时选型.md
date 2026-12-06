# CUDA 进阶专题：端侧部署硬约束与推理运行时选型

> 本文为 [Day 66 端侧部署实战](./README.md) 的硬件物理边界与工程选型深挖专题，跳过精度验证基础流程，直击**端侧 SoC 统一内存（Unified Memory）带宽屋顶**、**功耗墙 / 热节流（Thermal Throttling）与 DVFS 基准测试陷阱**，以及 **TensorRT / llama.cpp / MLC-LLM / ONNX Runtime / ExecuTorch** 五大推理运行时的底层差异与选型决策树。关联阅读：[Day 57 vLLM/TRT-LLM](../day57_vllm_trtllm/README.md)｜[Day 62 大模型量化](../day62_llm_quant/README.md)｜[Day 65 TensorRT 深入](../day65_tensorrt_deep/README.md)。

---

## 1. 端侧 SoC 的硬物理天花板：统一内存带宽屋顶

与数据中心独立 GPU（H100 HBM3 高达 **3,350 GB/s**）截然不同，端侧设备（Jetson、Apple Silicon、旗舰手机 SoC）普遍采用 **CPU / GPU / NPU 共享 LPDDR5/5X 统一内存（Unified Memory）**架构。虽然免去了 PCIe Host-Device 拷贝开销，但**物理内存带宽比数据中心低 1~2 个数量级**，成为端侧 LLM 与高帧率视觉模型的绝对死穴。

### 1.1 主流端侧平台带宽与 7B Q4 模型理论吞吐上限

对于自回归 Decode（Batch=1），每生成 1 个 Token 必须把整个模型权重（+ 当前 KV Cache）从 DRAM 完整读一遍。实测有效带宽利用率通常为理论峰值的 **70%~82%**，因此理论吐字速率天花板为：

$$\text{TPS}_{\max} \approx \frac{\text{BW}_{\text{peak}} \times \eta_{\text{eff}}}{\text{ModelBytes} + \text{KVCacheBytes}}$$

以 **Llama-3-8B Q4_K_M（权重约 4.9 GB，短上下文 KV 忽略不计）** 为例：

| 端侧硬件平台 | 内存规格 | 理论带宽 | 典型功耗 (TDP) | 8B-Q4 理论屋顶 ($\eta=0.78$) | 真实瓶颈特征 |
|---|---|---|---|---|---|
| **NVIDIA Jetson AGX Orin (64GB)** | 256-bit LPDDR5 | **204 GB/s** | 15W ~ 60W | ~32 tok/s | 强 Tensor Core，Prefill 极快，Decode 卡带宽 |
| **NVIDIA Jetson Orin Nano (8GB)** | 128-bit LPDDR5 | **68 GB/s** | 7W ~ 15W | ~10.8 tok/s | 8GB 共享内存被 OS+CUDA 上下文吃掉 ~2.5GB，极易 OOM |
| **Apple M3/M4 Max (128GB)** | 512-bit LPDDR5X | **400 ~ 546 GB/s** | 40W ~ 80W | **~64 ~ 86 tok/s** | 超大统一内存 + 超宽总线，端侧跑 70B Q4 独一档 |
| **旗舰手机 SoC（骁龙 8 Elite / 天玑 9400）** | 64-bit LPDDR5X | **~68 ~ 77 GB/s** | **3W ~ 6W 持续** | ~11 tok/s（峰值） | 持续受热墙与 App 4GB 内存上限（Jetsam）双重夹击 |

### 1.2 统一内存的隐形杀手：多引擎总线争抢（DRAM Contention）

```
  [ CPU (前处理/解码/ISP) ] ──┐
                              ├──► 共享 LPDDR5 内存控制器 (仅 68~204 GB/s) ──► DRAM
  [ GPU / NPU (模型推理) ]  ──┤
  [ 视频编解码 NVDEC/Camera ] ──┘
```

在自动驾驶、机器人与移动端实时管线中，摄像头 DMA 写入、CPU 图像缩放、视频编码与模型推理**同时争抢同一条 LPDDR 总线**。实操中单测纯模型能跑 30 FPS，一旦接入真实相机流与 ROS2 节点，有效带宽骤降 30%~40%，延迟瞬间突破 SLA——端侧压测必须**带全链路并发负载**进行，且务必使用 **Zero-Copy 零拷贝共享缓冲区（Jetson `EGLImage/NvBufSurface`、Android `AHardwareBuffer`）** 消除冗余内存搬运。

---

## 2. 热节流（Thermal Throttling）与 DVFS 基准测试陷阱

端侧部署最常见的「翻车报告」源于**突发态（Burst）与稳态（Sustained）基准测试的巨大鸿沟**：

1. **短跑 Benchmark 严重注水**：只跑 10 次推理取平均耗时，此时 SoC 处于冷机睿频状态（Boost Clock），手机能短暂飙到 12W、Jetson 飙到满频；但被动散热的手机在 **30~90 秒**后芯片结温触及 85°C~95°C，系统 DVFS 强制降频至 3W~5W 功耗包络，**稳态吞吐暴跌 40%~65%**！
2. **动态调频（DVFS）引入尾部延迟毛刺**：当推理请求间歇到达（如语音唤醒、稀疏检测帧）时，GPU 会在空闲毫秒内自动降频省电，下一帧到来时从低频爬升耗时数毫秒，导致 **P99 延迟比 P50 高出 3x 以上**。
3. **Jetson 与端侧正确压测规范**：
   - Jetson 上必须先用 `sudo nvpmodel -m <mode>` 锁定目标功耗档位（如 15W/30W/MAXN），并明确区分是否开启 `sudo jetson_clocks`（锁满频，测算力上限 vs 真实节能策略）；
   - 端侧 Benchmark 必须执行 **≥ 5~10 分钟的连续稳态压测**，同时通过 `tegrastats` / `powermetrics` 记录结温（Tj）、频率曲线、实时功耗与 **每瓦特吞吐（Tokens/s/W 或 FPS/W）**——在电池/车载平台上，**能效比往往比绝对速度更重要**。

---

## 3. 五大端侧推理运行时深度横向对比

端侧碎片化极其严重（NVIDIA CUDA、Apple Metal、高通 Hexagon NPU、ARM CPU、Android Vulkan），选错运行时往往意味着重写整套部署栈：

| 运行时框架 | 核心技术路线 | 量化生态 | 二进制体积 | 最佳适用硬件与场景 | 核心短板 |
|---|---|---|---|---|---|
| **TensorRT / TRT-LLM** | 闭源静态图编译 + Autotuning + 极致融合 | FP16 / INT8 / FP8 / AWQ / SmoothQuant | 大（依赖 CUDA/cuDNN，GB 级） | **NVIDIA Jetson / 车载 Orin / Thor** 绝对霸主 | 强绑定 NVIDIA，交叉编译与 Engine 构建耗时长 |
| **llama.cpp (GGML)** | 零依赖纯 C/C++ 手写 SIMD / CUDA / Metal Kernel | **GGUF K-Quants / IQ-Quants (1.5~8 bit)** | **极小（数 MB）** | **个人 PC / Apple Silicon / 纯 CPU 跑 LLM** 首选 | 仅专注自回归 LLM/VLM；高并发多 Batch 调度弱于 TRT-LLM |
| **MLC-LLM (TVM Relax)** | 编译器自动生成多后端 GPU Kernel | Group W4A16 / W3A16 / FP8 | 中等 | **跨平台 GPU 统一编译**（Metal / Vulkan / WebGPU / ROCm / CUDA） | 编译工具链复杂，调试 TVM Pass 门槛高 |
| **ONNX Runtime (ORT)** | 执行提供者（EP）插件化分发架构 | QDQ INT8 / Dynamic Quant / MatMulNBits | 中等（10~50 MB） | **通用 CV / 语音 / 多平台混合模型**（DirectML / CoreML / QNN / TensorRT EP） | 跨 EP 算子回退 CPU 易触发隐式拷贝拖慢延迟 |
| **ExecuTorch** | PyTorch 2.0 亲儿子，`torch.export` 无 Python 运行时 | TorchAO / XNNPACK / QNN / CoreML 委托 | **极小（<1 MB 核心 Runtime）** | **手机端（iOS/Android）与超轻嵌入式 MCU/NPU** | 生态较新，部分非标动态算子导出仍需改模型代码 |

### 端侧选型快速决策树

```
目标硬件是什么？
 ├─ NVIDIA Jetson / 工业工控机 (CUDA)
 │    ├─ 通用 CV / 多模态 / 极致吞吐 ──► TensorRT (+ TRT-LLM 跑大模型)
 │    └─ 快速验证 / 极低比特 LLM     ──► llama.cpp (CUDA 后端)
 ├─ Apple Silicon (Mac / iPhone / iPad)
 │    ├─ LLM 推理                    ──► llama.cpp (Metal) / MLX
 │    └─ 视觉 / 语音 (吃满 ANE NPU)  ──► CoreML / ExecuTorch (CoreML Delegate)
 └─ Android 手机 / 高通 / 联发科 SoC
      ├─ 必须调度 Hexagon NPU 省电    ──► Qualcomm QNN / ExecuTorch / ONNX Runtime (QNN EP)
      └─ 快速跨 GPU 跑通 LLM          ──► MLC-LLM (Vulkan/OpenCL) / llama.cpp (ARM KleidiAI + OpenCL)
```

---

## 4. 面试高频深挖 Q&A

1. **Q：为什么在手机 NPU（如高通 Hexagon HTP）上部署模型，模型明明支持 FP16，却几乎强制要求做 W8A16 或 INT8/INT4 定点量化？**
   - **答**：移动端 NPU（DSP/HVX 矢量引擎）的原生高吞吐矩阵乘单元主要是 **INT8/INT16 定点 MAC 阵列**，且片上紧耦合内存（TCM/VTCM）仅数 MB；FP16 不仅可能退化回功耗极高的 GPU/CPU 执行导致 2 分钟热降频，而且带宽与片上缓存压力翻倍，无法满足移动端的 3W 持续功耗包络。
2. **Q：llama.cpp 的 GGUF `Q4_K_M` 相比普通 W4A16（group_size=128）好在哪里？**
   - **答**：`Q4_K_M` 引入了两项实用创新：① **Super-Block 双层量化**（每 256 个权重作为一个超块，内部 8 个 32 元素子块的 Scale 和 Min 本身再被量化为 6-bit，把每参数等效位宽压到 ~4.5~4.8 bpw 同时保留极细的 32 元素粒度）；② **按层敏感度自动混合位宽**（`_M` 代表 Medium，自动将更敏感的 `attention.wv`、`feed_forward.w2` 与 `output.weight` 提升至 `Q6_K`，其余保持 `Q4_K`），精度显著优于均匀 4-bit。
3. **Q：ONNX Runtime 接入多个 Execution Provider（如 QNN EP + CPU EP）时最容易踩的性能暗坑是什么？**
   - **答**：**图割裂（Graph Partitioning）与隐式 Memcpy 乒乓**。只要模型中间夹了一个 NPU EP 不支持的冷门算子（如特殊 `ScatterND` 或 5D `Transpose`），ORT 会悄悄把图切成「NPU → CPU → NPU」三段，频繁的格式重排（NCHW↔NHWC）、反量化/重定量化与跨硬件同步开销，足以把 NPU 带来的加速全部抵消。部署前必须检查 ORT 图切分日志，确保核心主干是单一连续子图。
