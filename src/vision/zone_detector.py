from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.vision.detector import Detection


@dataclass(frozen=True)
class CountingLine:
    name: str
    orientation: str
    position: int
    start: int
    end: int
    direction_positive: Optional[str]
    direction_negative: Optional[str]

    def contains_span(self, x: int, y: int) -> bool:
        if self.orientation == "vertical":
            return self.start <= y <= self.end
        return self.start <= x <= self.end


@dataclass
class ControlZone:
    x1: int
    y1: int
    x2: int
    y2: int
    line_orientation: str
    line_position: int
    lines: tuple[CountingLine, ...]

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass
class MovementEvent:
    track_id: int
    object_class: str
    confidence: float
    direction: str
    x1: int
    y1: int
    x2: int
    y2: int
    line_name: str = "control_line"


class ZoneDetector:
    def __init__(
        self,
        zone_config: dict,
        frame_width: int,
        frame_height: int,
        line_orientation: str = "vertical",
        direction_positive: str = "in",
        direction_negative: str = "out",
        event_cooldown_frames: int = 45,
    ) -> None:
        x1 = int(frame_width * float(zone_config.get("x1_percent", 0.35)))
        y1 = int(frame_height * float(zone_config.get("y1_percent", 0.30)))
        x2 = int(frame_width * float(zone_config.get("x2_percent", 0.80)))
        y2 = int(frame_height * float(zone_config.get("y2_percent", 0.85)))

        line_orientation = line_orientation.lower().strip()
        if line_orientation not in {"vertical", "horizontal"}:
            raise ValueError("line_orientation должен быть vertical или horizontal")

        if line_orientation == "vertical":
            line_position = int((x1 + x2) / 2)
        else:
            line_position = int((y1 + y2) / 2)

        lines = self._build_lines(
            zone_config=zone_config,
            frame_width=frame_width,
            frame_height=frame_height,
            default_orientation=line_orientation,
            default_position=line_position,
            direction_positive=direction_positive,
            direction_negative=direction_negative,
            zone_bounds=(x1, y1, x2, y2),
        )

        self.zone = ControlZone(x1, y1, x2, y2, line_orientation, line_position, tuple(lines))
        self.direction_positive = direction_positive
        self.direction_negative = direction_negative
        self.event_cooldown_frames = int(event_cooldown_frames)
        self.previous_axis_position: dict[tuple[int, str], int] = {}
        self.last_event_frame: dict[tuple[int, str, str], int] = {}

    @staticmethod
    def _maybe_percent(config: dict, percent_key: str, absolute_key: str, size: int, default: int) -> int:
        if percent_key in config:
            return int(size * float(config[percent_key]))
        if absolute_key in config:
            return int(config[absolute_key])
        return int(default)

    def _build_lines(
        self,
        zone_config: dict,
        frame_width: int,
        frame_height: int,
        default_orientation: str,
        default_position: int,
        direction_positive: str,
        direction_negative: str,
        zone_bounds: tuple[int, int, int, int],
    ) -> list[CountingLine]:
        x1, y1, x2, y2 = zone_bounds
        raw_lines = zone_config.get("event_lines") or []

        if not raw_lines:
            if default_orientation == "vertical":
                start, end = y1, y2
            else:
                start, end = x1, x2
            return [
                CountingLine(
                    name="control_line",
                    orientation=default_orientation,
                    position=default_position,
                    start=start,
                    end=end,
                    direction_positive=direction_positive,
                    direction_negative=direction_negative,
                )
            ]

        lines: list[CountingLine] = []
        for index, raw_line in enumerate(raw_lines, start=1):
            orientation = str(raw_line.get("orientation", default_orientation)).lower().strip()
            if orientation not in {"vertical", "horizontal"}:
                raise ValueError("event_lines.orientation должен быть vertical или horizontal")

            if orientation == "vertical":
                position = self._maybe_percent(raw_line, "position_percent", "position", frame_width, default_position)
                start = self._maybe_percent(raw_line, "start_percent", "start", frame_height, y1)
                end = self._maybe_percent(raw_line, "end_percent", "end", frame_height, y2)
            else:
                position = self._maybe_percent(raw_line, "position_percent", "position", frame_height, default_position)
                start = self._maybe_percent(raw_line, "start_percent", "start", frame_width, x1)
                end = self._maybe_percent(raw_line, "end_percent", "end", frame_width, x2)

            if start > end:
                start, end = end, start

            lines.append(
                CountingLine(
                    name=str(raw_line.get("name") or f"line_{index}"),
                    orientation=orientation,
                    position=position,
                    start=start,
                    end=end,
                    direction_positive=raw_line.get("direction_positive", direction_positive),
                    direction_negative=raw_line.get("direction_negative", direction_negative),
                )
            )

        return lines

    def process(self, detection: "Detection", frame_number: int) -> Optional[MovementEvent]:
        cx, cy = detection.center
        if not self.zone.contains(cx, cy):
            return None

        current_by_orientation = {
            "vertical": cx,
            "horizontal": cy,
        }
        previous_by_orientation = {
            orientation: self.previous_axis_position.get((detection.track_id, orientation))
            for orientation in current_by_orientation
        }

        event: Optional[MovementEvent] = None
        for line in self.zone.lines:
            if not line.contains_span(cx, cy):
                continue

            current_position = current_by_orientation[line.orientation]
            previous_position = previous_by_orientation[line.orientation]
            if previous_position is None:
                continue

            direction: Optional[str] = None
            if previous_position < line.position <= current_position:
                direction = line.direction_positive
            elif previous_position > line.position >= current_position:
                direction = line.direction_negative

            if not direction:
                continue

            event_key = (detection.track_id, line.name, direction)
            last_frame = self.last_event_frame.get(event_key, -10**9)
            if frame_number - last_frame < self.event_cooldown_frames:
                continue

            self.last_event_frame[event_key] = frame_number
            event = MovementEvent(
                track_id=detection.track_id,
                object_class=detection.class_name,
                confidence=detection.confidence,
                direction=direction,
                x1=detection.x1,
                y1=detection.y1,
                x2=detection.x2,
                y2=detection.y2,
                line_name=line.name,
            )
            break

        for orientation, current_position in current_by_orientation.items():
            self.previous_axis_position[(detection.track_id, orientation)] = current_position

        return event

    def update(self, detections: list["Detection"], frame_number: int) -> list[MovementEvent]:
        events: list[MovementEvent] = []
        for detection in detections:
            event = self.process(detection, frame_number)
            if event is not None:
                events.append(event)
        return events

    def reset(self) -> None:
        self.previous_axis_position.clear()
        self.last_event_frame.clear()


@dataclass
class _Presence:
    first_seen: int
    last_seen: int
    object_class: str
    confidence: float
    box: tuple[int, int, int, int]
    counted_in: bool = False
    counted_out: bool = False


class PresenceCounter:
    """Counts cargo for a staging area (loading dock).

    A box is `incoming` once it has been present in the zone for a few frames
    (a forklift dropped it off), and `outgoing` once it disappears from the zone
    for a while (a truck picked it up). Stock = boxes currently on the dock.
    This does not rely on a box crossing any precise line.
    """

    def __init__(
        self,
        zone_config: dict,
        frame_width: int,
        frame_height: int,
        confirm_frames: int = 3,
        absent_frames: int = 15,
    ) -> None:
        x1 = int(frame_width * float(zone_config.get("x1_percent", 0.0)))
        y1 = int(frame_height * float(zone_config.get("y1_percent", 0.0)))
        x2 = int(frame_width * float(zone_config.get("x2_percent", 1.0)))
        y2 = int(frame_height * float(zone_config.get("y2_percent", 1.0)))

        # No counting lines in presence mode: only the dock rectangle is shown.
        self.zone = ControlZone(x1, y1, x2, y2, "vertical", int((x1 + x2) / 2), tuple())
        self.confirm_frames = int(confirm_frames)
        self.absent_frames = int(absent_frames)
        self.tracks: dict[int, _Presence] = {}

    def update(self, detections: list["Detection"], frame_number: int) -> list[MovementEvent]:
        events: list[MovementEvent] = []
        seen: set[int] = set()

        for detection in detections:
            cx, cy = detection.center
            if not self.zone.contains(cx, cy):
                continue

            seen.add(detection.track_id)
            state = self.tracks.get(detection.track_id)
            if state is None:
                state = _Presence(
                    first_seen=frame_number,
                    last_seen=frame_number,
                    object_class=detection.class_name,
                    confidence=detection.confidence,
                    box=detection.box,
                )
                self.tracks[detection.track_id] = state

            state.last_seen = frame_number
            state.object_class = detection.class_name
            state.confidence = detection.confidence
            state.box = detection.box

            if not state.counted_in and frame_number - state.first_seen >= self.confirm_frames:
                state.counted_in = True
                events.append(self._event(detection.track_id, state, "in", "dock_in"))

        for track_id, state in list(self.tracks.items()):
            if track_id in seen:
                continue
            if (
                state.counted_in
                and not state.counted_out
                and frame_number - state.last_seen >= self.absent_frames
            ):
                state.counted_out = True
                events.append(self._event(track_id, state, "out", "dock_out"))
            # Forget tracks that left long ago to keep the dict small.
            if state.counted_out and frame_number - state.last_seen > self.absent_frames * 4:
                del self.tracks[track_id]

        return events

    @staticmethod
    def _event(track_id: int, state: "_Presence", direction: str, line_name: str) -> MovementEvent:
        x1, y1, x2, y2 = state.box
        return MovementEvent(
            track_id=track_id,
            object_class=state.object_class,
            confidence=state.confidence,
            direction=direction,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            line_name=line_name,
        )

    def reset(self) -> None:
        self.tracks.clear()
