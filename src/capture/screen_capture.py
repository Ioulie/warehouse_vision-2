from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mss
import numpy as np


@dataclass
class CaptureFrame:
    frame: np.ndarray
    source_name: str


class ScreenRegionCapture:
    def __init__(self, region: dict[str, int], source_name: str = "screen_region") -> None:
        self.region = {
            "left": int(region["x"]),
            "top": int(region["y"]),
            "width": int(region["width"]),
            "height": int(region["height"]),
        }
        self.source_name = source_name
        self._sct: Optional[mss.mss] = None

    def open(self) -> None:
        self._sct = mss.mss()

    def read(self) -> Tuple[bool, Optional[CaptureFrame]]:
        if self._sct is None:
            self.open()

        assert self._sct is not None
        screenshot = self._sct.grab(self.region)
        frame_bgra = np.array(screenshot)
        frame_bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)
        return True, CaptureFrame(frame=frame_bgr, source_name=self.source_name)

    def release(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None
