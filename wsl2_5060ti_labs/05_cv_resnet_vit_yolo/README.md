# 专题五：传统深度学习与计算机视觉实战（ResNet / ViT / YOLO）

> **目标**：在 RTX 5060 Ti 16GB 上掌握标准视觉分类与目标检测全流程，同时体会 `BF16 AMP`、`torch.compile` 与 WSL2 文件系统 I/O 优化对训练吞吐的影响。

---

## 快速运行命令

### 1. ResNet / ViT 图像分类

```bash
# 离线冒烟测试（自动生成 4 类可分纹理图，10 秒观察精度升到 90%+）
python wsl2_5060ti_labs/05_cv_resnet_vit_yolo/train_cls_resnet_vit.py --smoke-test

# 真实 CIFAR-10 训练 ResNet-18（开启 torch.compile 对比加速）
python wsl2_5060ti_labs/05_cv_resnet_vit_yolo/train_cls_resnet_vit.py \
  --arch resnet18 --dataset cifar10 --epochs 15 --batch-size 128 --compile

# 迁移学习微调 ViT-Tiny（16GB 显存可轻松开 64~128 批大小）
python wsl2_5060ti_labs/05_cv_resnet_vit_yolo/train_cls_resnet_vit.py \
  --arch vit_tiny --dataset cifar10 --pretrained --epochs 10 --batch-size 64
```

### 2. YOLO11 / YOLOv8 目标检测

```bash
# 离线冒烟测试（自动生成矩形/圆形/三角形带标注检测集并训练验证）
python wsl2_5060ti_labs/05_cv_resnet_vit_yolo/train_yolo_detect.py --smoke-test

# 使用 YOLO11n 预训练权重在几何检测集上完整微调 30 轮
python wsl2_5060ti_labs/05_cv_resnet_vit_yolo/train_yolo_detect.py \
  --model yolo11n.pt --epochs 30 --imgsz 640 --batch 16
```
