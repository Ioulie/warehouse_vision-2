from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

from src.utils.file_utils import ensure_dir
from src.vision.detector import Detection
from src.vision.zone_detector import MovementEvent


@dataclass
class Counters:
    recognized_count: int = 0
    incoming_count: int = 0
    outgoing_count: int = 0
    warehouse_stock: int = 0


class EventManager:
    def __init__(
        self,
        output_root: Union[str, Path],
        start_stock: int = 0,
        save_events_csv: bool = True,
        save_events_json: bool = True,
        save_detections: bool = True,
    ) -> None:
        self.output_root = Path(output_root)
        self.events_dir = ensure_dir(self.output_root / "events")
        self.detections_dir = ensure_dir(self.output_root / "detections")
        self.start_stock = int(start_stock)
        self.counters = Counters(warehouse_stock=self.start_stock)
        self.events: list[dict[str, Any]] = []
        self.last_event_text = "No events yet"
        self.save_events_csv = save_events_csv
        self.save_events_json = save_events_json
        self.save_detections = save_detections

        self.events_csv_path = self.events_dir / "events.csv"
        self.events_json_path = self.events_dir / "events.json"
        self.latest_event_json_path = self.events_dir / "latest_event.json"
        self.detections_csv_path = self.detections_dir / "detections.csv"

        self._events_file = None
        self._events_writer: Optional[csv.DictWriter] = None
        self._detections_file = None
        self._detections_writer: Optional[csv.DictWriter] = None

    def __enter__(self) -> "EventManager":
        self._open_files()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _open_files(self) -> None:
        event_fields = [
            "time", "frame", "event_type", "track_id", "object_class",
            "confidence", "zone", "line", "direction", "source", "x1", "y1", "x2", "y2",
            "recognized_count", "incoming_count", "outgoing_count", "warehouse_stock"
        ]
        if self.save_events_csv:
            self._events_file = self.events_csv_path.open("w", newline="", encoding="utf-8")
            self._events_writer = csv.DictWriter(self._events_file, fieldnames=event_fields)
            self._events_writer.writeheader()

        if self.save_events_json:
            self.events_json_path.write_text("[]\n", encoding="utf-8")
            self.latest_event_json_path.write_text("{}\n", encoding="utf-8")

        if self.save_detections:
            detection_fields = [
                "time", "frame", "track_id", "class_id", "object_class", "confidence",
                "x1", "y1", "x2", "y2", "cx", "cy", "source"
            ]
            self._detections_file = self.detections_csv_path.open("w", newline="", encoding="utf-8")
            self._detections_writer = csv.DictWriter(self._detections_file, fieldnames=detection_fields)
            self._detections_writer.writeheader()

    def close(self) -> None:
        if self._events_file is not None:
            self._events_file.close()
            self._events_file = None
        if self._detections_file is not None:
            self._detections_file.close()
            self._detections_file = None

    def update_recognized(self, count: int) -> None:
        """How many objects YOLO recognizes on the current frame (for the HUD)."""
        self.counters.recognized_count = int(count)

    def record_detection(self, frame_number: int, detection: Detection, source: str) -> None:
        if self._detections_writer is None:
            return

        cx, cy = detection.center
        row = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "frame": frame_number,
            "track_id": detection.track_id,
            "class_id": detection.class_id,
            "object_class": detection.class_name,
            "confidence": round(detection.confidence, 4),
            "x1": detection.x1,
            "y1": detection.y1,
            "x2": detection.x2,
            "y2": detection.y2,
            "cx": cx,
            "cy": cy,
            "source": source,
        }
        self._detections_writer.writerow(row)
        if self._detections_file is not None:
            self._detections_file.flush()

    def record_event(self, frame_number: int, event: MovementEvent, source: str) -> dict[str, Any]:
        if event.direction == "in":
            self.counters.incoming_count += 1
            self.counters.warehouse_stock += 1
        elif event.direction == "out":
            self.counters.outgoing_count += 1
            self.counters.warehouse_stock = max(0, self.counters.warehouse_stock - 1)

        row = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "frame": frame_number,
            "event_type": "movement_detected",
            "track_id": event.track_id,
            "object_class": event.object_class,
            "confidence": round(event.confidence, 4),
            "zone": "control_zone",
            "line": event.line_name,
            "direction": event.direction,
            "source": source,
            "x1": event.x1,
            "y1": event.y1,
            "x2": event.x2,
            "y2": event.y2,
            **asdict(self.counters),
        }

        if self._events_writer is not None:
            self._events_writer.writerow(row)
            if self._events_file is not None:
                self._events_file.flush()

        self.events.append(row)
        self._write_json_files(row)
        self.last_event_text = f"{row['time']} | {event.object_class} | {event.direction} | id={event.track_id}"
        return row

    def _write_json_files(self, latest_event: dict[str, Any]) -> None:
        if not self.save_events_json:
            return

        self.events_json_path.write_text(
            json.dumps(self.events, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.latest_event_json_path.write_text(
            json.dumps(latest_event, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def reset_counters(self) -> None:
        self.counters = Counters(warehouse_stock=self.start_stock)
        self.last_event_text = "Counters reset"
