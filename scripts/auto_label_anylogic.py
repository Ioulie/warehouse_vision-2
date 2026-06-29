from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.file_utils import ensure_dir


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create bootstrap YOLO labels for AnyLogic warehouse frames.")
    parser.add_argument("--input", default="dataset/raw_frames")
    parser.add_argument("--output", default="dataset/autolabeled")
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--class-name", default="load_unit")
    parser.add_argument("--min-area", type=int, default=90)
    parser.add_argument("--max-area-ratio", type=float, default=0.03)
    parser.add_argument("--min-width", type=int, default=8)
    parser.add_argument("--min-height", type=int, default=8)
    parser.add_argument("--max-aspect", type=float, default=8.0)
    parser.add_argument("--scene-x1", type=float, default=0.00)
    parser.add_argument("--scene-y1", type=float, default=0.08)
    parser.add_argument("--scene-x2", type=float, default=1.00)
    parser.add_argument("--scene-y2", type=float, default=0.78)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser


def image_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def make_mask(frame: np.ndarray, scene_box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = scene_box
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)

    # AnyLogic load units are usually bright colored blocks. The mask intentionally
    # ignores low-saturation warehouse floor/racks and very dark UI elements.
    mask = ((saturation > 65) & (value > 80)).astype(np.uint8) * 255

    # Reduce isolated pixels and join tiny pieces of the same rendered object.
    mask = cv2.medianBlur(mask, 3)
    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    full_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = mask
    return full_mask


def boxes_from_mask(
    mask: np.ndarray,
    min_area: int,
    max_area_ratio: float,
    min_width: int,
    min_height: int,
    max_aspect: float,
) -> list[tuple[int, int, int, int]]:
    height, width = mask.shape[:2]
    max_area = int(width * height * max_area_ratio)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []

    for component_id in range(1, count):
        x, y, w, h, area = stats[component_id]
        if area < min_area or area > max_area:
            continue
        if w < min_width or h < min_height:
            continue

        aspect = max(w / max(h, 1), h / max(w, 1))
        if aspect > max_aspect:
            continue

        pad = 2
        x1 = clamp(int(x) - pad, 0, width - 1)
        y1 = clamp(int(y) - pad, 0, height - 1)
        x2 = clamp(int(x + w) + pad, 0, width - 1)
        y2 = clamp(int(y + h) + pad, 0, height - 1)
        boxes.append((x1, y1, x2, y2))

    return boxes


def to_yolo_line(class_id: int, box: tuple[int, int, int, int], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def draw_preview(frame: np.ndarray, boxes: list[tuple[int, int, int, int]], class_name: str) -> np.ndarray:
    preview = frame.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            preview,
            class_name,
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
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

    total_boxes = 0
    for index, image_path in enumerate(files, start=1):
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"Skip unreadable image: {image_path}")
            continue

        height, width = frame.shape[:2]
        scene_box = (
            int(width * args.scene_x1),
            int(height * args.scene_y1),
            int(width * args.scene_x2),
            int(height * args.scene_y2),
        )
        mask = make_mask(frame, scene_box)
        boxes = boxes_from_mask(
            mask=mask,
            min_area=args.min_area,
            max_area_ratio=args.max_area_ratio,
            min_width=args.min_width,
            min_height=args.min_height,
            max_aspect=args.max_aspect,
        )

        label_lines = [to_yolo_line(args.class_id, box, width, height) for box in boxes]
        shutil.copy2(image_path, images_dir / image_path.name)
        (labels_dir / f"{image_path.stem}.txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""))

        if args.preview:
            preview = draw_preview(frame, boxes, args.class_name)
            cv2.imwrite(str(previews_dir / image_path.name), preview)

        total_boxes += len(boxes)
        if index % 25 == 0:
            print(f"Labeled {index}/{len(files)} images; boxes so far: {total_boxes}")

    (output_dir / "classes.txt").write_text(f"{args.class_name}\n", encoding="utf-8")
    print(f"Done. Images: {len(files)}, boxes: {total_boxes}, output: {output_dir}")


if __name__ == "__main__":
    main()
