from __future__ import annotations

from pathlib import Path
from datetime import datetime
from typing import Union


def ensure_dir(path: Union[str, Path]) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def timestamp_for_filename() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_region(region: str) -> dict[str, int]:
    try:
        x, y, width, height = [int(item.strip()) for item in region.split(",")]
    except Exception as exc:
        raise ValueError("Регион должен быть задан в формате x,y,width,height") from exc

    if width <= 0 or height <= 0:
        raise ValueError("Ширина и высота региона должны быть больше нуля")

    return {"x": x, "y": y, "width": width, "height": height}
