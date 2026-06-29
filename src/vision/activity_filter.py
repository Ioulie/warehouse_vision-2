from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import hypot
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.vision.detector import Detection


@dataclass
class TrackActivity:
    positions: deque[tuple[int, int]] = field(default_factory=deque)
    last_seen_frame: int = 0
    last_active_frame: int = -10**9


class ActivityFilter:
    """Keeps only detections that behave like transported cargo.

    The color model detects every visible colored box, including inventory sitting
    on racks. For event accounting we need moving boxes, so a track becomes
    active only after its center moves enough over a short frame window.
    """

    def __init__(self, config: dict | None = None) -> None:
        config = config or {}
        self.enabled = bool(config.get("enabled", False))
        self.lookback_frames = int(config.get("lookback_frames", 8))
        self.min_motion_pixels = float(config.get("min_motion_pixels", 10.0))
        self.keep_active_frames = int(config.get("keep_active_frames", 18))
        self.stale_frames = int(config.get("stale_frames", 120))
        self.tracks: dict[int, TrackActivity] = {}

    def update(self, detections: list["Detection"], frame_number: int) -> list["Detection"]:
        if not self.enabled:
            return detections

        visible_ids = set()
        for detection in detections:
            visible_ids.add(detection.track_id)
            state = self.tracks.setdefault(detection.track_id, TrackActivity())
            state.last_seen_frame = frame_number
            if state.positions.maxlen != self.lookback_frames:
                state.positions = deque(state.positions, maxlen=self.lookback_frames)
            state.positions.append(detection.center)

            if self._motion_span(state.positions) >= self.min_motion_pixels:
                state.last_active_frame = frame_number

        self._drop_stale_tracks(frame_number, visible_ids)

        return [
            detection
            for detection in detections
            if self.is_active(detection.track_id, frame_number)
        ]

    def is_active(self, track_id: int, frame_number: int) -> bool:
        if not self.enabled:
            return True
        state = self.tracks.get(track_id)
        if state is None:
            return False
        return frame_number - state.last_active_frame <= self.keep_active_frames

    @staticmethod
    def _motion_span(positions: deque[tuple[int, int]]) -> float:
        if len(positions) < 2:
            return 0.0

        xs = [point[0] for point in positions]
        ys = [point[1] for point in positions]
        return hypot(max(xs) - min(xs), max(ys) - min(ys))

    def _drop_stale_tracks(self, frame_number: int, visible_ids: set[int]) -> None:
        stale_ids = [
            track_id
            for track_id, state in self.tracks.items()
            if track_id not in visible_ids and frame_number - state.last_seen_frame > self.stale_frames
        ]
        for track_id in stale_ids:
            del self.tracks[track_id]

    def reset(self) -> None:
        self.tracks.clear()
