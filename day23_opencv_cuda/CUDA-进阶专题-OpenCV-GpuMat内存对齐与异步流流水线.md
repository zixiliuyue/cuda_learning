# CUDA 进阶专题：OpenCV GpuMat 内存对齐与异步流流水线

> **前置基础**：2D 像素映射、BT.601 灰度化与 3×3 高斯模糊内核见 [./README.md](./README.md)。本文深入 `cv::cuda` 工业视觉管线核心：**`GpuMat` 2D Pitch 对齐**、**`HostMem` 锁页异步 DMA**、**`StreamAccessor` 桥接外部流**，以及根除隐式 CPU-GPU 同步。

---

## 1. `GpuMat` 2D Pitched 内存（`step` vs `cols * elemSize`）

`cv::cuda::GpuMat` 默认调用 **`cudaMallocPitch`**，将每行字节跨度 `step` 向上对齐至 **256/512 字节**整数倍以契合 GPU 缓存行：

```
例：width=1920, CV_8UC3 (有效行宽 5760 B) ──► 512B 对齐 step = 6144 B (每行尾填充 384 B!)
Row 0: [ 5760 B 像素 ][ 384 B Padding ]
Row 1: [ 5760 B 像素 ][ 384 B Padding ]
       |<------- step = 6144 B ------->|
```

**花屏/越界头号坑**：对 `isContinuous() == false` 的 `GpuMat`（含 ROI 视图）用 `ptr[y * cols + x]` 线性寻址。**标准解法**是传入轻量值语义视图 **`cv::cuda::PtrStepSz<T>`**（自动按 `y * step` 字节偏移寻址，零拷贝兼容 ROI）：

```cpp
#include <opencv2/core/cuda_types.hpp>
__global__ void normalize_kernel(cv::cuda::PtrStepSz<uchar3> src, cv::cuda::PtrStepSz<float3> dst) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < src.cols && y < src.rows) {
        uchar3 p = src(y, x); // 底层展开为 ((uchar3*)((uchar*)data + y * step))[x]
        dst(y, x) = make_float3(p.x / 255.f, p.y / 255.f, p.z / 255.f);
    }
}
```

---

## 2. `cv::cuda::HostMem` 锁页内存与异步 DMA

普通 `cv::Mat` 位于可分页内存，`upload(h_mat, stream)` 会退化为 **同步阻塞**。实现真异步 DMA 与翻倍 PCIe 带宽必须用 `cv::cuda::HostMem`：

| `AllocType` | 底层 API | 适用场景 |
|---|---|---|
| `PAGE_LOCKED`（主力） | `cudaHostAllocDefault` | **真异步 `upload/download` 必备**，PCIe 带宽翻倍 |
| `SHARED` | `cudaHostAllocMapped` | Zero-Copy（Jetson 统一内存首选） |
| `WRITE_COMBINED` | `cudaHostAllocWriteCombined` | CPU 只写不读（采集卡帧写入，免污染 CPU 缓存） |

---

## 3. `StreamAccessor` 桥接原生 `cudaStream_t` 与消除隐式同步

将 **NVDEC → OpenCV 预处理 → 自定义归一化 → TensorRT** 压进同一条非阻塞原生流，全程零气泡：

```cpp
#include <opencv2/core/cuda_stream_accessor.hpp>
cudaStream_t raw_stream;
cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking);
cv::cuda::Stream cv_stream = cv::cuda::StreamAccessor::wrapStream(raw_stream); // 不接管销毁

cv::cuda::cvtColor(d_bgr, d_rgb, cv::COLOR_BGR2RGB, 0, cv_stream);
cv::cuda::resize(d_rgb, d_res, cv::Size(640, 640), 0, 0, cv::INTER_LINEAR, cv_stream);
normalize_kernel<<<grid, block, 0, raw_stream>>>(d_res, d_trt_in);
trt_ctx->enqueueV3(raw_stream);
```

### OpenCV 视觉链 4 大“隐式同步杀手”
1. **漏传 `stream` 参数**：默认 `Stream::Null()` 绑定 0 流，强行同步设备上所有其他非阻塞流。
2. **热循环内临时创建/析构 `GpuMat`**：触发 `cudaMallocPitch` / `cudaFree`（全设备同步）；应预分配复用或开启 **`cv::cuda::BufferPool(cv_stream)`** + `setBufferPoolUsage(true)`。
3. **调用返回 CPU 标量的归约接口（`sum`/`minMaxLoc`）**：隐式触发 D2H + 流同步，改用设备端 `GpuMat` 输出重载。
4. **循环内重复 `createGaussianFilter`**：Filter 内部含权重拷显存，须在初始化期创建并跨帧复用。

---

## 4. 面试深挖 Q&A

- **Q1：能否把 `GpuMat.data` 直接喂给 TensorRT 输入绑定？**
  A：几乎不行。`GpuMat` 既为 **HWC 交错** 又带 **Row Padding（`step > cols * elemSize`）**；标准做法是用单个融合 Kernel 一步完成 `BGR→RGB + 归一化 + HWC→NCHW + 去 Pitch`。
- **Q2：为何 GPU 图像处理中 `uchar4`（BGRA）常比 `uchar3`（BGR）更快？**
  A：3 字节未对齐 4/16 字节硬件字长，Warp 读取跨多扇区无法合并为单条 `LDG.32/128`；且 OpenCV 诸多 CUDA 算子只为 C1/C4 提供快路径。
- **Q3：双缓冲视频管线如何防 CPU 覆写正在 DMA 上传的 `HostMem`？**
  A：配 2 组 `(HostMem, GpuMat, stream, upload_done_event)`，轮转回旧槽位前仅 `cudaEventSynchronize(upload_done_event)` 确认 DMA 结束，无需等待整帧推理完成。

---

**关联学习**：[Day 07 合并访问](../day07_coalesced_access/README.md) · [Day 10 CUDA Streams](../day10_streams/README.md) · [Day 15 2D 卷积 Halo](../day15_image_filter/README.md) · [Day 24 TensorRT](../day24_tensorrt/README.md)
