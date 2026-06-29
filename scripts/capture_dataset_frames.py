from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.capture.chrome_window_capture import ChromeWindowCapture, find_window_info, list_visible_windows
from src.capture.screen_capture import CaptureFrame, ScreenRegionCapture
from src.capture.video_file_capture import VideoFileCapture
from src.utils.file_utils import ensure_dir, parse_region


DEFAULT_WINDOW_KEYWORDS = ["Distribution Center", "Simulation - AnyLogic"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture raw AnyLogic frames for YOLO training.")
    parser.add_argument("--source", default="window", choices=["window", "screen", "video"])
    parser.add_argument("--output", default="dataset/raw_frames")
    parser.add_argument("--frames", type=int, default=400)
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--resize-width", type=int, default=1280)
    parser.add_argument(
        "--crop-percent",
        default=None,
        help="Optional crop before resize as x1,y1,x2,y2 in percents from 0 to 1. Example: 0.03,0.10,0.97,0.75",
    )
    parser.add_argument("--region", default=None, help="Screen region for --source screen: x,y,width,height")
    parser.add_argument("--video", default=None, help="Video path for --source video")
    parser.add_argument(
        "--keyword",
        action="append",
        dest="keywords",
        help="Window title keyword. Can be repeated. Defaults to Distribution Center / Simulation - AnyLogic.",
    )
    parser.add_argument("--prefix", default="anylogic")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--allow-fallback", action="store_true", help="Allow fallback region if window is not found.")
    return parser


def resize_even(frame, resize_width: int):
    if resize_width <= 0:
        return frame

    height, width = frame.shape[:2]
    if width <= resize_width:
        return frame

    scale = resize_width / width
    new_width = resize_width - (resize_width % 2)
    new_height = int(height * scale)
    new_height -= new_height % 2
    return cv2.resize(frame, (max(2, new_width), max(2, new_height)), interpolation=cv2.INTER_AREA)


def parse_crop_percent(value: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    if not value:
        return None

    try:
        x1, y1, x2, y2 = [float(item.strip()) for item in value.split(",")]
    except Exception as exc:
        raise ValueError("--crop-percent must be x1,y1,x2,y2") from exc

    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("--crop-percent values must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")

    return x1, y1, x2, y2


def crop_frame(frame, crop_percent: Optional[tuple[float, float, float, float]]):
    if crop_percent is None:
        return frame

    height, width = frame.shape[:2]
    x1p, y1p, x2p, y2p = crop_percent
    x1 = int(width * x1p)
    y1 = int(height * y1p)
    x2 = int(width * x2p)
    y2 = int(height * y2p)
    return frame[y1:y2, x1:x2]


def get_capture(args) -> object:
    if args.source == "video":
        if not args.video:
            raise ValueError("--source video requires --video path")
        return VideoFileCapture(args.video)

    if args.source == "screen":
        if not args.region:
            raise ValueError("--source screen requires --region x,y,width,height")
        return ScreenRegionCapture(parse_region(args.region), source_name="dataset_screen")

    keywords = args.keywords or DEFAULT_WINDOW_KEYWORDS
    if find_window_info(keywords) is None and not args.allow_fallback:
        print("AnyLogic simulation window was not found.")
        print("Open the simulation window and run this command again.")
        print("Visible windows:")
        for window in list_visible_windows():
            print(
                f"- owner={window['owner']!r} title={window['title']!r} "
                f"region={window['x']},{window['y']},{window['width']},{window['height']}"
            )
        raise SystemExit(2)

    return ChromeWindowCapture(
        keywords=keywords,
        fallback_region={"x": 100, "y": 100, "width": 1280, "height": 720},
    )


def read_capture(capture) -> tuple[bool, Optional[CaptureFrame]]:
    return capture.read()


def main() -> None:
    args = build_parser().parse_args()
    output_dir = ensure_dir(args.output)
    capture = get_capture(args)
    crop_percent = parse_crop_percent(args.crop_percent)
    saved_files: list[str] = []

    try:
        for frame_index in range(args.start_index, args.start_index + args.frames):
            ok, capture_frame = read_capture(capture)
            if not ok or capture_frame is None:
                print("Frame stream ended.")
                break

            frame = crop_frame(capture_frame.frame, crop_percent)
            frame = resize_even(frame, args.resize_width)
            filename = f"{args.prefix}_{frame_index:06d}.jpg"
            path = output_dir / filename
            cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
            saved_files.append(filename)

            if len(saved_files) % 25 == 0:
                print(f"Saved {len(saved_files)} frames...")

            if args.interval > 0:
                time.sleep(args.interval)
    finally:
        capture.release()

    manifest = {
        "source": args.source,
        "keywords": args.keywords or DEFAULT_WINDOW_KEYWORDS,
        "frames_requested": args.frames,
        "frames_saved": len(saved_files),
        "resize_width": args.resize_width,
        "crop_percent": args.crop_percent,
        "files": saved_files,
    }
    (output_dir / "capture_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done. Saved {len(saved_files)} frames to {output_dir}")


if __name__ == "__main__":
    main()
