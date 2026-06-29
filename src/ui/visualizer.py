from __future__ import annotations

import cv2
import numpy as np

from src.events.event_manager import EventManager
from src.vision.detector import Detection
from src.vision.zone_detector import ControlZone, CountingLine


class Visualizer:
    def __init__(self, window_name: str = "AnyLogic Simulation Vision") -> None:
        self.window_name = window_name

    def draw(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        zone: ControlZone,
        event_manager: EventManager,
        fps: float,
        paused: bool = False,
    ) -> np.ndarray:
        image = frame.copy()

        self._draw_zone(image, zone)
        self._draw_detections(image, detections)
        self._draw_panel(image, event_manager, fps, paused)

        return image

    @staticmethod
    def _draw_zone(image: np.ndarray, zone: ControlZone) -> None:
        cv2.rectangle(image, (zone.x1, zone.y1), (zone.x2, zone.y2), (255, 255, 0), 2)

        for line in zone.lines:
            Visualizer._draw_counting_line(image, line)

        cv2.putText(
            image,
            "YOLO control zone",
            (zone.x1, max(20, zone.y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_counting_line(image: np.ndarray, line: CountingLine) -> None:
        if line.direction_positive and not line.direction_negative:
            color = (0, 220, 0)
        elif line.direction_negative and not line.direction_positive:
            color = (0, 165, 255)
        else:
            color = (0, 255, 255)

        if line.orientation == "vertical":
            point1 = (line.position, line.start)
            point2 = (line.position, line.end)
            label_pos = (line.position + 8, max(20, line.start + 24))
        else:
            point1 = (line.start, line.position)
            point2 = (line.end, line.position)
            label_pos = (line.start + 8, max(20, line.position - 8))

        cv2.line(image, point1, point2, color, 2)
        cv2.putText(
            image,
            line.name,
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_detections(image: np.ndarray, detections: list[Detection]) -> None:
        for detection in detections:
            x1, y1, x2, y2 = detection.box
            cx, cy = detection.center
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.circle(image, (cx, cy), 4, (0, 0, 255), -1)

            label = f"id:{detection.track_id} {detection.class_name} {detection.confidence:.2f}"
            label_y = max(20, y1 - 8)
            cv2.putText(
                image,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_panel(image: np.ndarray, event_manager: EventManager, fps: float, paused: bool) -> None:
        counters = event_manager.counters
        lines = [
            f"FPS: {fps:.1f}",
            f"Recognized: {counters.recognized_count}",
            f"Incoming: {counters.incoming_count}",
            f"Outgoing: {counters.outgoing_count}",
            f"Stock: {counters.warehouse_stock}",
            f"Last: {event_manager.last_event_text}",
            "Keys: Q exit | S screenshot | R reset | P pause",
        ]
        if paused:
            lines.insert(0, "PAUSED")

        x, y = 12, 25
        line_height = 25
        panel_width = 620
        panel_height = line_height * len(lines) + 15

        overlay = image.copy()
        cv2.rectangle(overlay, (5, 5), (panel_width, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, image, 0.55, 0, image)

        for index, line in enumerate(lines):
            cv2.putText(
                image,
                line,
                (x, y + index * line_height),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    def show(self, image: np.ndarray) -> int:
        cv2.imshow(self.window_name, image)
        return cv2.waitKey(1) & 0xFF
