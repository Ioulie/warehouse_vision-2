from __future__ import annotations

import time


class FPSCounter:
    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self._last_time = time.perf_counter()
        self._fps = 0.0

    def update(self) -> float:
        current_time = time.perf_counter()
        elapsed = current_time - self._last_time
        self._last_time = current_time

        if elapsed <= 0:
            return self._fps

        instant_fps = 1.0 / elapsed
        if self._fps == 0.0:
            self._fps = instant_fps
        else:
            self._fps = self._fps * self.smoothing + instant_fps * (1.0 - self.smoothing)

        return self._fps
