#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向四：传统深度学习与计算机视觉分类训练（ResNet / ViT）

亮点：
  1. 支持 ResNet-18/50 与 ViT-Tiny/Base（优先调用 timm，未装 timm 时自动回退 torchvision）；
  2. 支持三种数据源：synthetic（纯内存生成 4 类可分纹理图像，离线跑通精度跃升）、
     cifar10（自动下载标准数据集）、imagefolder（自定义 train/val 目录）；
  3. 完整集成 BF16 AMP、Label Smoothing、Cosine LR、torch.compile 可选开关与 WSL2 盘符警告。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

LABS_ROOT = Path(__file__).resolve().parents[1]
if str(LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(LABS_ROOT))
CURR_DIR = Path(__file__).resolve().parent

import common_utils  # noqa: E402


def build_synthetic_pattern_dataset(num_samples: int, img_size: int, seed: int):
    """生成 4 类几何纹理样本（横条纹/竖条纹/棋盘格/中心圆盘），确保离线训练也能学到真实特征。"""
    import torch
    from torch.utils.data import TensorDataset

    gen = torch.Generator().manual_seed(seed)
    images = torch.zeros((num_samples, 3, img_size, img_size), dtype=torch.float32)
    labels = torch.arange(num_samples, dtype=torch.long) % 4

    coords = torch.linspace(-1.0, 1.0, img_size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    stripe_idx = torch.arange(img_size)

    for i in range(num_samples):
        cls_id = int(labels[i].item())
        noise = torch.randn((3, img_size, img_size), generator=gen) * 0.12
        base = torch.zeros((3, img_size, img_size), dtype=torch.float32)
        if cls_id == 0:
            # 类别 0：横向周期条纹（偏红）
            pat = ((stripe_idx // 4) % 2).float().view(img_size, 1).expand(img_size, img_size)
            base[0] = pat * 0.8 + 0.1
        elif cls_id == 1:
            # 类别 1：纵向周期条纹（偏绿）
            pat = ((stripe_idx // 4) % 2).float().view(1, img_size).expand(img_size, img_size)
            base[1] = pat * 0.8 + 0.1
        elif cls_id == 2:
            # 类别 2：棋盘格（偏蓝）
            grid_x = (stripe_idx // 6) % 2
            grid_y = (stripe_idx // 6) % 2
            pat = (grid_y.view(-1, 1) ^ grid_x.view(1, -1)).float()
            base[2] = pat * 0.8 + 0.1
        else:
            # 类别 3：中心亮圆盘（偏黄）
            radius = torch.sqrt(xx**2 + yy**2)
            pat = (radius < 0.55).float()
            base[0] = pat * 0.75 + 0.1
            base[1] = pat * 0.75 + 0.1
        images[i] = (base + noise).clamp(0.0, 1.0)

    return TensorDataset(images, labels)


def build_classifier_model(arch: str, num_classes: int, pretrained: bool):
    """构造分类模型，优先用 timm 以支持 vit_tiny 等轻量化变体，否则回退 torchvision。"""
    import torchvision.models as tv_models
    import torch.nn as nn

    timm_map = {
        "resnet18": "resnet18",
        "resnet50": "resnet50",
        "vit_tiny": "vit_tiny_patch16_224",
        "vit_base": "vit_base_patch16_224",
    }
    try:
        import timm

        timm_name = timm_map[arch]
        return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes)
    except Exception:
        pass

    # torchvision 回退路径
    if arch == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch in ("vit_tiny", "vit_base"):
        weights = tv_models.ViT_B_16_Weights.DEFAULT if pretrained else None
        model = tv_models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    raise ValueError(f"不支持的模型架构: {arch}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ResNet / ViT 图像分类训练（AMP + torch.compile）")
    parser.add_argument("--arch", choices=["resnet18", "resnet50", "vit_tiny", "vit_base"], default="resnet18", help="骨干网络")
    parser.add_argument("--dataset", choices=["synthetic", "cifar10", "imagefolder"], default="cifar10", help="数据集来源")
    parser.add_argument("--data-dir", default=str(CURR_DIR / "data" / "cv_datasets"), help="数据集目录")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "cls"), help="输出目录")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=64, help="批大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader 进程数（WSL2 建议 2~6）")
    parser.add_argument("--pretrained", action="store_true", help="加载 ImageNet 预训练权重做迁移学习")
    parser.add_argument("--compile", action="store_true", help="开启 torch.compile() 加速")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟测试：使用合成纹理数据集跑 3 轮")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    output_dir = common_utils.ensure_dir(args.output_dir)

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        import torchvision.datasets as tv_datasets
        import torchvision.transforms as T
    except ImportError as exc:
        print(
            f"[缺少依赖] {exc}\n"
            "请先安装 CV 依赖：bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile cv",
            file=sys.stderr,
        )
        return 1

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()

    dataset_mode = "synthetic" if args.smoke_test else args.dataset
    img_size = 224 if args.arch.startswith("vit") else (64 if dataset_mode == "synthetic" else 128)
    epochs = min(args.epochs, 4) if args.smoke_test else args.epochs
    batch_size = min(args.batch_size, 32) if args.smoke_test else args.batch_size

    if dataset_mode == "synthetic":
        train_ds = build_synthetic_pattern_dataset(160, img_size=img_size, seed=args.seed)
        val_ds = build_synthetic_pattern_dataset(48, img_size=img_size, seed=args.seed + 1)
        num_classes = 4
        workers = 0
    elif dataset_mode == "cifar10":
        data_root = Path(args.data_dir)
        common_utils.warn_if_windows_drvfs(data_root, purpose="CIFAR-10 数据集")
        train_tf = T.Compose([T.Resize((img_size, img_size)), T.RandomHorizontalFlip(), T.ToTensor()])
        val_tf = T.Compose([T.Resize((img_size, img_size)), T.ToTensor()])
        train_ds = tv_datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=train_tf)
        val_ds = tv_datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=val_tf)
        num_classes = 10
        workers = args.num_workers
    else:
        data_root = Path(args.data_dir)
        common_utils.warn_if_windows_drvfs(data_root, purpose="ImageFolder 数据集")
        train_tf = T.Compose([T.RandomResizedCrop(img_size), T.RandomHorizontalFlip(), T.ToTensor()])
        val_tf = T.Compose([T.Resize(int(img_size * 1.14)), T.CenterCrop(img_size), T.ToTensor()])
        train_ds = tv_datasets.ImageFolder(str(data_root / "train"), transform=train_tf)
        val_ds = tv_datasets.ImageFolder(str(data_root / "val"), transform=val_tf)
        num_classes = len(train_ds.classes)
        workers = args.num_workers

    pin = bool(dev["cuda_available"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)

    model = build_classifier_model(args.arch, num_classes=num_classes, pretrained=(args.pretrained and not args.smoke_test))
    model = model.to(dev["device"])
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    print(
        f"[分类训练] arch={args.arch} | dataset={dataset_mode} (classes={num_classes}) | "
        f"img_size={img_size} | 设备={dev['gpu_name']} ({dev['amp_dtype_name']})"
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = bool(dev["cuda_available"])
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not dev["bf16_supported"]))
    logger = common_utils.MetricsLogger(output_dir / f"metrics_{args.arch}.jsonl")

    best_acc = 0.0
    best_ckpt = output_dir / f"best_{args.arch}.pt"

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            t0 = time.perf_counter()
            running_loss = 0.0
            seen = 0
            for xb, yb in train_loader:
                xb = xb.to(dev["device"], non_blocking=pin)
                yb = yb.to(dev["device"], non_blocking=pin)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=dev["device"], dtype=dev["amp_dtype"], enabled=use_amp):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item()) * xb.size(0)
                seen += xb.size(0)
            scheduler.step()

            model.eval()
            correct = 0
            val_total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(dev["device"], non_blocking=pin)
                    yb = yb.to(dev["device"], non_blocking=pin)
                    with torch.amp.autocast(device_type=dev["device"], dtype=dev["amp_dtype"], enabled=use_amp):
                        preds = model(xb).argmax(dim=1)
                    correct += int((preds == yb).sum().item())
                    val_total += xb.size(0)

            val_acc = correct / max(1, val_total)
            throughput = seen / max(1e-6, time.perf_counter() - t0)
            rec = logger.log(
                epoch,
                {"train_loss": round(running_loss / max(1, seen), 4), "val_acc": round(val_acc, 4), "img_per_sec": round(throughput, 1)},
            )
            print(
                f"  epoch {epoch:2d}/{epochs} | loss={rec['train_loss']:.4f} | val_acc={val_acc * 100:5.1f}% | "
                f"speed={throughput:6.1f} img/s | peak_vram={rec['peak_allocated_mb']} MB"
            )
            if val_acc >= best_acc:
                best_acc = val_acc
                torch.save({"arch": args.arch, "state_dict": model.state_dict(), "val_acc": val_acc}, best_ckpt)
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice(f"CV 分类 ({args.arch})"), file=sys.stderr)
        return 2

    print(f"[完成] 最佳验证准确率={best_acc * 100:.1f}% | 权重已保存: {best_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
