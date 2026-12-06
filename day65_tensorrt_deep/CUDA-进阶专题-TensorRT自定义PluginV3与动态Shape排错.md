# CUDA 进阶专题：TensorRT 自定义 PluginV3 与动态 Shape 排错

> 本文为 [Day 65 TensorRT 深入](./README.md) 的工程架构升级与线上排错深挖专题，跳过基础 ONNX 导出与 `IPluginV2DynamicExt` 骨架，直击 **TensorRT 10+ `IPluginV3` 能力/构建/运行解耦架构**、**Dynamic Shape Optimization Profile 调优与多 Profile 并发切换**，以及使用 **`trtexec --dumpLayerInfo` 与 Polygraphy 精准定位静默 FP16 溢出 / INT8 回退**。关联阅读：[Day 24 TensorRT 入门](../day24_tensorrt/README.md)｜[Day 60 PTQ 校准](../day60_ptq_calibration/README.md)｜[Day 66 端侧部署](../day66_edge_deploy/README.md)。

---

## 1. `IPluginV3` 架构演进：彻底取代已废弃的 `IPluginV2`

TensorRT 10 起全面废弃 `IPluginV2DynamicExt` 家族，核心痛点在于 V2 把**插件元数据、构建期 Shape/精度协商、运行期执行与序列化**全塞进同一个臃肿接口类里，导致：
- 无法原生支持 **Data-Dependent Output Shapes（DDS，数据依赖输出形状，如 NonZero / NMS / MoE 路由）**；
- 无法原生接收与产出 **Shape Tensor**；
- 序列化靠手动裸写 `char*` 字节流，极易内存越界且版本升级不兼容；
- 构建期与运行期强耦合，无法在不链接构建逻辑的极简 Runtime 中安全加载。

### 1.1 V3 三权分立架构（Capability Pattern）

`IPluginV3` 自身几乎为空壳，仅通过 `getCapabilityInterface(PluginCapabilityType)` 按需返回三大正交能力接口：

```
                        ┌──────────────────────┐
                        │      IPluginV3       │  (统一句柄 + clone())
                        └──────────┬───────────┘
                                   │ getCapabilityInterface(type)
         ┌─────────────────────────┼─────────────────────────┐
         ▼                         ▼                         ▼
┌─────────────────────┐  ┌───────────────────────┐  ┌──────────────────────────┐
│  IPluginV3OneCore   │  │   IPluginV3OneBuild   │  │   IPluginV3OneRuntime    │
│ ─────────────────── │  │ ───────────────────── │  │ ──────────────────────── │
│ • getPluginName()   │  │ • getOutputShapes()   │  │ • enqueue() [调 CUDA]     │
│ • getPluginVersion()│  │   (支持 IDimensionExpr│  │ • onShapeChange()        │
│ • getPluginNamespace│  │    + DDS 符号上限推导)  │  │ • attachToContext()      │
│                     │  │ • getOutputDataTypes()│  │ • getFieldsToSerialize() │
│ (全周期只读元数据)    │  │ • supportsFormatComb  │  │   (结构化 KV 序列化！)    │
│                     │  │ • getWorkspaceSize()  │  │ • setTactic()            │
└─────────────────────┘  └───────────────────────┘  └──────────────────────────┘
```

**V3 相比 V2 的四项核心工程红利**：
1. **原生结构化序列化**：`getFieldsToSerialize()` 返回标准 `PluginFieldCollection*`，彻底告别手写 `memcpy` 偏移量与字节序 Bug；对应 `IPluginCreatorV3One::createPlugin(..., TensorRTPhase phase)` 可区分 `kBUILD` 与 `kRUNTIME` 阶段。
2. **自定义 Tactic Autotuning**：`IPluginV3OneBuild::getValidTactics()` 允许开发者为同一个自定义算子暴露多个 CUDA Kernel 变体（如不同 Block Tile 尺寸），由 TensorRT Builder 在构建期实测自动挑最快的，并在运行期通过 `setTactic()` 绑定。
3. **支持数据依赖输出（DDS）**：`getOutputShapes()` 通过 `IExprBuilder::declareSizeTensor()` 声明动态输出上界，让原本无法入图的动态稀疏/路由算子无缝纳入 Engine。
4. **明确区分 `onShapeChange` 与 `enqueue`**：形状未变时不会重复触发昂贵的形状准备逻辑，极度友好于 CUDA Graph 捕获（见 [Day 92 CUDA Graph](../day92_cuda_graph/README.md)）。

```cpp
// IPluginV3 核心能力分发骨架（TensorRT 10+）
class MyFusedRoPEPlugin : public nvinfer1::IPluginV3,
                          public nvinfer1::IPluginV3OneCore,
                          public nvinfer1::IPluginV3OneBuild,
                          public nvinfer1::IPluginV3OneRuntime {
public:
    nvinfer1::IPluginCapability* getCapabilityInterface(
        nvinfer1::PluginCapabilityType type) noexcept override {
        switch (type) {
            case nvinfer1::PluginCapabilityType::kCORE:    return static_cast<IPluginV3OneCore*>(this);
            case nvinfer1::PluginCapabilityType::kBUILD:   return static_cast<IPluginV3OneBuild*>(this);
            case nvinfer1::PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        }
        return nullptr;
    }
    // 运行期绑定实际 CUDA Kernel（注意必须严格使用传入的 cudaStream_t）
    int32_t enqueue(nvinfer1::PluginTensorDesc const* inDesc,
                    nvinfer1::PluginTensorDesc const* outDesc,
                    void const* const* inputs, void* const* outputs,
                    void* workspace, cudaStream_t stream) noexcept override {
        launch_fused_rope_kernel(inputs[0], outputs[0], inDesc[0].dims, stream);
        return 0;
    }
};
```

---

## 2. Dynamic Shape Optimization Profiles 深度调优与避坑

面对动态 Batch 或动态序列长度，必须配置 `IOptimizationProfile` 的 `(MIN, OPT, MAX)` 三元组。三者职责截然不同，配错极易引发严重性能退化或显存爆炸：

| 锚点 | Builder 构建期作用 | 常见误配踩坑 |
|---|---|---|
| **`MIN`** | 合法输入下界；决定某些算子能否裁剪零长度分支 | 设得过小（如 `1`）而业务最小是 `8`，偶尔迫使 Builder 排除向量化对齐的 fast tactic |
| **`OPT`** | **Autotuning 实测基准！** Builder 只在 `OPT` 形状上跑所有候选 Kernel 选最快者 | 把 `OPT` 随手设成 `MAX` 或 `MIN`，导致线上真实高频形状跑在次优 Tile Kernel 上慢 30%+ |
| **`MAX`** | **静态激活显存池分配上界！** 决定 Engine 预分配的 Activation Memory 大小 | 设得过宽（如实际最大 Batch=16 却填 128），导致单 Engine 白白吃光数 GB 显存 |

### 多 Profile 分段与并发切换（Multi-Profile）
当输入跨度极大（如 Batch 从 1 到 64，或序列长从 128 到 8192），单一 Profile 无法兼顾小图低延迟与大图高吞吐。正确做法是**注册多个 Profile**（例如 Profile 0: `B∈[1,4,8]`，Profile 1: `B∈[9,32,64]`）：
- **严禁多线程共享同一个 `IExecutionContext` 切换 Profile**！每个并发工作流必须持有独立 `IExecutionContext`，并绑定专属 Profile，否则会触发隐式锁争抢与显存覆盖崩溃。
- TensorRT 8.5+ 必须使用异步接口 `context->setOptimizationProfileAsync(profileIdx, stream)`，切忌调用已废弃且会阻塞 Host 的同步 `setOptimizationProfile()`。

---

## 3. 诊断静默 FP16 溢出与 INT8 回退实战套路

TensorRT 开启 `--fp16` 或 `--int8` 后最隐蔽的线上灾难是：**Engine 构建毫无报错，但推理输出突然出现 `NaN` / `Inf`（FP16 溢出），或者某些层悄悄回退到 FP32/FP16 导致延迟不降反升（静默回退）**。

### 3.1 用 `trtexec` 透视每层真实精度与融合结果

```bash
# 导出逐层融合拓扑、真实执行精度、Tactic 名称与耗时（必加 detailed！）
trtexec --onnx=model.onnx --fp16 --int8 \
        --minShapes=input:1x3x224x224 --optShapes=input:8x3x224x224 --maxShapes=input:16x3x224x224 \
        --profilingVerbosity=detailed \
        --dumpLayerInfo --exportLayerInfo=layer_info.json \
        --exportProfile=profile.json
```

拿到 `layer_info.json` 后重点核查三个字段：
1. **`Inputs` / `Outputs` 的 `Format/Type`**：若标称 INT8 的网络在某 Conv/MatMul 前后频繁出现 `Reformat` 节点或类型跳回 `Half/Float`，说明该层被 **Myelin 融合器判定 INT8 更慢**或 **Q/DQ 放置违反了 TensorRT 融合规则**（例如 Q/DQ 未紧贴权重/输入，或残差 Add 的两个分支 Scale 未对齐导致无法走 INT8 融合）。
2. **`TacticName`**：若看到 `cudnn` / `cask` 退化为通用 `pointwise` / `generic` Tactic，往往是因为 Dynamic Shape 通道未 16/32 对齐或 Workspace 预算（`--memPoolSize=workspace:4096MiB`）给得太小导致高性能 Kernel 被剪枝。

### 3.2 用 Polygraphy 二分定位「毒瘤溢出层」

FP16 最大正规数仅 `65504`，Transformer 的 `LayerNorm` 方差求和、`Pow(x, 2)`、Attention Score 缩放前乘积或大通道 `ReduceSum` 极易产生 `>65504` 的中间值并在下一层彻底染毒整张张量为 `NaN`。手动逐层打点极耗时，标准工业利器是 NVIDIA **Polygraphy**：

```bash
# 第一步：逐层对齐 ONNXRuntime(FP32) 与 TensorRT(FP16) 的输出误差，直接标红首个出错节点！
polygraphy run model.onnx \
    --onnxrt --trt --fp16 \
    --trt-outputs mark all --onnx-outputs mark all \
    --atol 1e-2 --rtol 1e-2 \
    --fail-fast

# 第二步：对复杂计算图自动二分查找最小化精度退化子图，或自动搜索需强制回退 FP32 的最小层集合
polygraphy debug precision model.onnx --fp16 \
    --mode=bisect --check polygraphy run polygraphy_debug.engine --trt --load-inputs inputs.json --validate
```

找到罪魁祸首层（如某 `Pow` 或 `LayerNorm` 子图）后，在 Builder 阶段开启强类型或精度约束即可手术刀式修复，而不必把整网回退 FP32：
```python
# TensorRT 10 推荐：先开启 kOBEY_PRECISION_CONSTRAINTS（或使用 Strongly Typed Network）
config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
for i in range(network.num_layers):
    layer = network.get_layer(i)
    if layer.name in problematic_fp32_layers:
        layer.precision = trt.DataType.FLOAT
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.DataType.FLOAT)
```

---

## 4. 面试高频深挖 Q&A

1. **Q：TensorRT 10 推出的 Strongly Typed Network（强类型网络）和传统 `FP16/INT8` BuilderFlag 有什么本质区别？**
   - **答**：传统弱类型模式下，设置 `BuilderFlag.FP16` 只是「给编译器一个可选提示」，TensorRT 仍可能基于耗时评估把某层偷偷改回 FP32 或把某层激进降到 FP16 引发溢出；强类型模式下，网络中每一条 Tensor 边的数据类型严格由计算图显式决定（通过 Cast / Q / DQ 节点），Builder **绝对服从类型契约**，彻底消灭「静默精度漂移」与「回退不可控」问题。
2. **Q：为什么在 Custom Plugin 的 `enqueue()` 里绝对不能调用 `cudaDeviceSynchronize()` 或使用默认流 `0`？**
   - **答**：TensorRT 运行期依赖传入的 `cudaStream_t` 编排多分支并行执行与 CUDA Graph 捕获；使用默认流会破坏流并发性，而在 `enqueue()` 中调用 `cudaDeviceSynchronize()` 会直接导致 **CUDA Graph Capture 报错失败**并拖垮整条异步流水线。
3. **Q：同一个 ONNX 在 A100 上构建出的 `.engine` 文件，可以直接拷贝到 L40S 或不同 TensorRT 小版本上运行吗？**
   - **答**：**默认绝对不行**。`.engine` 深度绑定目标 GPU 的 SM 架构（Compute Capability）、SM 数量与 TensorRT 精确版本号。若需跨同类架构分发，需开启 `BuilderFlag.HARDWARE_COMPATIBLE`（仅限 Ampere+ 且有 ~5%~10% 性能折损）或 `VERSION_COMPATIBLE`（嵌入精简 Runtime）。
