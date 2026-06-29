from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.file_utils import ensure_dir


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split autolabeled YOLO data into train/val/test folders.")
    parser.add_argument("--input", default="dataset/autolabeled")
    parser.add_argument("--output", default="dataset/warehouse_yolo")
    parser.add_argument("--class-name", action="append", default=None)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def image_files(images_dir: Path) -> list[Path]:
    return sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def has_labels(image_path: Path, labels_dir: Path) -> bool:
    label_path = labels_dir / f"{image_path.stem}.txt"
    return label_path.exists() and label_path.stat().st_size > 0


def copy_pair(image_path: Path, label_path: Path, output_root: Path, split: str) -> None:
    image_out = ensure_dir(output_root / "images" / split) / image_path.name
    label_out = ensure_dir(output_root / "labels" / split) / f"{image_path.stem}.txt"
    shutil.copy2(image_path, image_out)
    if label_path.exists():
        shutil.copy2(label_path, label_out)
    else:
        label_out.write_text("", encoding="utf-8")


def read_classes(input_root: Path, cli_classes: list[str] | None) -> list[str]:
    if cli_classes:
        return cli_classes

    classes_path = input_root / "classes.txt"
    if classes_path.exists():
        classes = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if classes:
            return classes

    return ["load_unit"]


def write_data_yaml(output_root: Path, classes: list[str]) -> None:
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(classes))
    data_yaml = f"""path: .
train: images/train
val: images/val
test: images/test

names:
{names}
"""
    (output_root / "data.yaml").write_text(data_yaml, encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    input_root = Path(args.input)
    output_root = Path(args.output)
    images_dir = input_root / "images"
    labels_dir = input_root / "labels"

    images = image_files(images_dir)
    if not images:
        raise SystemExit(f"No images found in {images_dir}")

    total_before = len(images)
    images = [p for p in images if has_labels(p, labels_dir)]
    skipped = total_before - len(images)
    if skipped:
        print(f"Skipped {skipped} images with empty labels (kept {len(images)})")
    if not images:
        raise SystemExit("No images with labels found.")

    ratios_sum = args.train + args.val + args.test
    if ratios_sum <= 0:
        raise SystemExit("Split ratios must be positive.")

    train_ratio = args.train / ratios_sum
    val_ratio = args.val / ratios_sum

    if output_root.exists():
        shutil.rmtree(output_root)

    random.seed(args.seed)
    random.shuffle(images)

    train_count = max(1, int(len(images) * train_ratio))
    val_count = max(1, int(len(images) * val_ratio)) if len(images) >= 3 else 0
    if train_count + val_count > len(images):
        val_count = max(0, len(images) - train_count)

    split_map = {
        "train": images[:train_count],
        "val": images[train_count : train_count + val_count],
        "test": images[train_count + val_count :],
    }

    for split, split_images in split_map.items():
        for image_path in split_images:
            copy_pair(image_path, labels_dir / f"{image_path.stem}.txt", output_root, split)

    classes = read_classes(input_root, args.class_name)
    write_data_yaml(output_root, classes)

    stats = [
        f"classes={classes}",
        f"total={len(images)}",
        f"train={len(split_map['train'])}",
        f"val={len(split_map['val'])}",
        f"test={len(split_map['test'])}",
    ]
    (output_root / "dataset_stats.txt").write_text("\n".join(stats) + "\n", encoding="utf-8")
    print("\n".join(stats))
    print(f"YOLO dataset ready: {output_root}")


if __name__ == "__main__":
    main()
