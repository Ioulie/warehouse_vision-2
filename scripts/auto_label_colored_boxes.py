from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.file_utils import ensure_dir


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES = ["box_red", "box_yellow", "box_blue", "box_green"]
COLORS = {
    "box_red": (255, 40, 40),
    "box_yellow": (255, 220, 0),
    "box_blue": (40, 160, 255),
    "box_green": (80, 220, 80),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Auto-label fixed-color AnyLogic boxes for YOLO.")
    parser.add_argument("--input", default="dataset/boxes_frames_600")
    parser.add_argument("--output", default="dataset/boxes_color_autolabeled")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--min-area", type=int, default=45)
    parser.add_argument("--max-area", type=int, default=1800)
    parser.add_argument("--min-width", type=int, default=5)
    parser.add_argument("--min-height", type=int, default=5)
    parser.add_argument("--max-aspect", type=float, default=3.8)
    parser.add_argument("--min-fill", type=float, default=0.32)
    parser.add_argument("--pad", type=int, default=3)
    parser.add_argument(
        "--label-roi",
        default="0.02,0.22,0.98,0.98",
        help="Only keep boxes with center inside x1,y1,x2,y2 fractions. Use empty string to disable.",
    )
    parser.add_argument("--limit", type=int, default=0)
    return parser


def image_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def color_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    red = rgb[:, :, 0].astype(np.int16)
    green = rgb[:, :, 1].astype(np.int16)
    blue = rgb[:, :, 2].astype(np.int16)

    return {
        "box_red": (red > 145) & (green < 120) & (blue < 120) & ((red - green) > 45) & ((red - blue) > 45),
        "box_yellow": (red > 150) & (green > 125) & (blue < 115) & ((red - blue) > 70) & ((green - blue) > 55),
        "box_blue": (blue > 135) & (red < 125) & ((blue - red) > 45) & ((blue - green) > -20),
        "box_green": (green > 130) & (red < 145) & (blue < 145) & ((green - red) > 25) & ((green - blue) > 20),
    }


def component_boxes(
    mask: np.ndarray,
    min_area: int,
    max_area: int,
    min_width: int,
    min_height: int,
    max_aspect: float,
    min_fill: float,
    pad: int,
) -> list[tuple[int, int, int, int]]:
    height, width = mask.shape
    labels, count = ndimage.label(mask)
    if count == 0:
        return []

    boxes: list[tuple[int, int, int, int]] = []
    objects = ndimage.find_objects(labels)
    for component_id, component_slice in enumerate(objects, start=1):
        if component_slice is None:
            continue

        ys, xs = component_slice
        x1, x2 = xs.start, xs.stop
        y1, y2 = ys.start, ys.stop
        box_width = x2 - x1
        box_height = y2 - y1
        area = int((labels[component_slice] == component_id).sum())

        if area < min_area or area > max_area:
            continue
        if box_width < min_width or box_height < min_height:
            continue

        aspect = max(box_width / max(box_height, 1), box_height / max(box_width, 1))
        if aspect > max_aspect:
            continue

        fill_ratio = area / max(box_width * box_height, 1)
        if fill_ratio < min_fill:
            continue

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(width - 1, x2 + pad)
        y2 = min(height - 1, y2 + pad)
        boxes.append((x1, y1, x2, y2))

    return boxes


def parse_label_roi(value: str | None) -> tuple[float, float, float, float] | None:
    if not value:
        return None
    try:
        x1, y1, x2, y2 = [float(item.strip()) for item in value.split(",")]
    except Exception as exc:
        raise ValueError("--label-roi must be x1,y1,x2,y2 fractions") from exc
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("--label-roi values must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    return x1, y1, x2, y2


def in_label_roi(box: tuple[int, int, int, int], width: int, height: int, roi: tuple[float, float, float, float] | None) -> bool:
    if roi is None:
        return True
    x1p, y1p, x2p, y2p = roi
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    return x1p <= cx <= x2p and y1p <= cy <= y2p


def to_yolo_line(class_id: int, box: tuple[int, int, int, int], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def draw_preview(image: Image.Image, labels: list[tuple[str, tuple[int, int, int, int]]]) -> Image.Image:
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    for class_name, box in labels:
        color = COLORS[class_name]
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0], max(0, box[1] - 16)), class_name.replace("box_", ""), fill=color, font=font)
    return preview


def main() -> None:
    args = build_parser().parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    images_dir = ensure_dir(output_dir / "images")
    labels_dir = ensure_dir(output_dir / "labels")
    previews_dir = ensure_dir(output_dir / "previews")

    files = image_files(input_dir)
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"No images found in {input_dir}")

    class_to_id = {name: index for index, name in enumerate(CLASSES)}
    label_roi = parse_label_roi(args.label_roi)
    totals = {name: 0 for name in CLASSES}
    labeled_images = 0

    for index, image_path in enumerate(files, start=1):
        image = Image.open(image_path).convert("RGB")
        rgb = np.array(image)
        height, width = rgb.shape[:2]
        masks = color_masks(rgb)
        labels: list[tuple[str, tuple[int, int, int, int]]] = []

        for class_name in CLASSES:
            boxes = component_boxes(
                masks[class_name],
                min_area=args.min_area,
                max_area=args.max_area,
                min_width=args.min_width,
                min_height=args.min_height,
                max_aspect=args.max_aspect,
                min_fill=args.min_fill,
                pad=args.pad,
            )
            for box in boxes:
                if not in_label_roi(box, width, height, label_roi):
                    continue
                labels.append((class_name, box))
                totals[class_name] += 1

        shutil.copy2(image_path, images_dir / image_path.name)
        yolo_lines = [to_yolo_line(class_to_id[class_name], box, width, height) for class_name, box in labels]
        (labels_dir / f"{image_path.stem}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        if labels:
            labeled_images += 1

        if args.preview:
            draw_preview(image, labels).save(previews_dir / image_path.name, quality=92)

        if index % 50 == 0:
            print(f"Labeled {index}/{len(files)} images; boxes: {sum(totals.values())}")

    (output_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    summary = [f"images={len(files)}", f"labeled_images={labeled_images}"]
    summary.extend(f"{class_name}={totals[class_name]}" for class_name in CLASSES)
    (output_dir / "autolabel_stats.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
