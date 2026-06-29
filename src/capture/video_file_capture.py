from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2

from src.capture.screen_capture import CaptureFrame


class VideoFileCapture:
    def __init__(self, path: Union[str, Path]) -> None:
        self.path = str(path)
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Не удалось открыть видеофайл: {self.path}")

    def read(self) -> Tuple[bool, Optional[CaptureFrame]]:
        if self._cap is None:
            self.open()

        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok:
            return False, None
        return True, CaptureFrame(frame=frame, source_name="video_file")

    def fps(self) -> float:
        if self._cap is None:
            return 25.0
        value = self._cap.get(cv2.CAP_PROP_FPS)
        return float(value) if value and value > 0 else 25.0

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class CameraCapture:
    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = int(camera_index)
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Не удалось открыть камеру с индексом: {self.camera_index}")

    def read(self) -> Tuple[bool, Optional[CaptureFrame]]:
        if self._cap is None:
            self.open()

        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok:
            return False, None
        return True, CaptureFrame(frame=frame, source_name="camera")

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
