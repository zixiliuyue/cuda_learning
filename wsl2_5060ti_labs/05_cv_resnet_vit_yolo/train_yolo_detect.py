#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向四：YOLO 目标检测训练实战（Ultralytics YOLOv8 / YOLO11）

亮点：
  1. 内置几何目标检测数据集生成器：自动绘制矩形/圆形/三角形并写出精准 YOLO 归一化框标签
     与 data.yaml，方便离线端到端验证目标检测全流程；
  2. 支持切换预训练微调（如 yolo11n.pt / yolov8s.pt）或从架构 YAML 从零训练（yolo11n.yaml）；
  3. 自动开启 AMP 混合精度并提示 WSL2 /mnt/* 数据读取性能坑。
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

LABS_ROOT = Path(__file__).resolve().parents[1]
if str(LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(LABS_ROOT))
CURR_DIR = Path(__file__).resolve().parent

import common_utils  # noqa: E402


def generate_synthetic_yolo_dataset(
    dataset_dir: Path,
    num_train: int = 36,
    num_val: int = 12,
    img_size: int = 320,
    seed: int = 42,
) -> Path:
    """生成带精确边界框标注的三分类（square / circle / triangle）YOLO 格式数据集。"""
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    classes = ["square", "circle", "triangle"]
    colors = [(220, 60, 60), (50, 175, 95), (60, 120, 230)]

    for split, count in [("train", num_train), ("val", num_val)]:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            bg = (rng.randint(215, 248), rng.randint(215, 248), rng.randint(215, 248))
            img = Image.new("RGB", (img_size, img_size), bg)
            draw = ImageDraw.Draw(img)
            label_lines: list[str] = []

            # 每张图放置 2 个互不重叠（不同象限）的目标，保证标签干净准确
            quadrants = [(0, 0), (img_size // 2, img_size // 2)]
            for qx, qy in quadrants:
                cls_id = rng.randrange(len(classes))
                box_w = rng.randint(img_size // 6, img_size // 3)
                box_h = rng.randint(img_size // 6, img_size // 3)
                x1 = qx + rng.randint(8, max(9, img_size // 2 - box_w - 8))
                y1 = qy + rng.randint(8, max(9, img_size // 2 - box_h - 8))
                x2 = x1 + box_w
                y2 = y1 + box_h
                col = colors[cls_id]

                if cls_id == 0:
                    draw.rectangle((x1, y1, x2, y2), fill=col, outline=(30, 30, 30), width=2)
                elif cls_id == 1:
                    draw.ellipse((x1, y1, x2, y2), fill=col, outline=(30, 30, 30), width=2)
                else:
                    draw.polygon([((x1 + x2) // 2, y1), (x1, y2), (x2, y2)], fill=col, outline=(30, 30, 30))

                cx = ((x1 + x2) / 2.0) / img_size
                cy = ((y1 + y2) / 2.0) / img_size
                nw = box_w / float(img_size)
                nh = box_h / float(img_size)
                label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            stem = f"{split}_{idx:04d}"
            img.save(img_dir / f"{stem}.png")
            (lbl_dir / f"{stem}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")

    yaml_path = dataset_dir / "data.yaml"
    yaml_content = (
        f"path: {dataset_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: square\n"
        "  1: circle\n"
        "  2: triangle\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    return yaml_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8 / YOLO11 目标检测训练实战")
    parser.add_argument("--model", default="yolo11n.pt", help="模型权重或结构配置（离线冒烟默认用 yolo11n.yaml）")
    parser.add_argument("--data", default=None, help="自定义 data.yaml 路径（不填则自动生成合成几何检测集）")
    parser.add_argument("--output-dir", default=str(CURR_DIR / "outputs" / "yolo"), help="训练结果保存目录")
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=640, help="输入分辨率")
    parser.add_argument("--batch", type=int, default=16, help="批大小（16GB 显存 640px 可开 16~32）")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader 工作进程数")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟测试：生成几何检测集并使用 yolo11n.yaml 跑 2 轮")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    common_utils.setup_seed(args.seed)
    output_dir = common_utils.ensure_dir(args.output_dir)

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        print(
            f"[缺少依赖] {exc}\n"
            "请先安装 CV 依赖：bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile cv",
            file=sys.stderr,
        )
        return 1

    dev = common_utils.configure_blackwell_torch()
    common_utils.reset_peak_vram()

    if args.data and not args.smoke_test:
        data_yaml = Path(args.data)
        common_utils.warn_if_windows_drvfs(data_yaml, purpose="YOLO 数据集")
    else:
        demo_dir = output_dir / "synthetic_yolo_dataset"
        img_size = 320 if args.smoke_test else min(args.imgsz, 640)
        print(f"[数据] 正在生成三分类几何图形 YOLO 数据集 -> {demo_dir}")
        data_yaml = generate_synthetic_yolo_dataset(demo_dir, img_size=img_size, seed=args.seed)

    model_spec = "yolo11n.yaml" if args.smoke_test and args.model == "yolo11n.pt" else args.model
    epochs = 2 if args.smoke_test else args.epochs
    imgsz = 320 if args.smoke_test else args.imgsz
    batch = min(args.batch, 8) if args.smoke_test else args.batch
    workers = 0 if args.smoke_test else args.workers
    device_arg = 0 if dev["cuda_available"] else "cpu"

    print(
        f"[YOLO 训练] model={model_spec} | data={data_yaml} | epochs={epochs} | "
        f"imgsz={imgsz} | batch={batch} | device={device_arg}"
    )

    try:
        model = YOLO(model_spec)
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            workers=workers,
            device=device_arg,
            project=str(output_dir),
            name="exp",
            exist_ok=True,
            amp=bool(dev["cuda_available"]),
            seed=args.seed,
            plots=False,
        )
        val_dir = Path(data_yaml).parent / "images" / "val"
        sample_imgs = sorted(val_dir.glob("*.png"))
        if sample_imgs:
            preds = model.predict(source=str(sample_imgs[0]), imgsz=imgsz, device=device_arg, verbose=False)
            print(f"[推理校验] 验证图 {sample_imgs[0].name} 检测到目标框数: {len(preds[0].boxes)}")
    except torch.cuda.OutOfMemoryError:
        print(common_utils.format_oom_advice("YOLO 目标检测"), file=sys.stderr)
        return 2

    vram = common_utils.get_vram_stats_mb()
    print(f"[完成] 显存峰值={vram['peak_allocated_mb']} MB | 输出目录={output_dir / 'exp'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
