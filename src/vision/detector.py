from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from shutil import copy2
from typing import Iterable, Optional, Union

import numpy as np


@dataclass
class Detection:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> tuple[int, int]:
        return int((self.x1 + self.x2) / 2), int((self.y1 + self.y2) / 2)

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


class YOLODetector:
    KNOWN_ULTRALYTICS_MODELS = {
        "yolo11n.pt",
        "yolo11s.pt",
        "yolo11m.pt",
        "yolo11l.pt",
        "yolo11x.pt",
    }

    def __init__(
        self,
        model_path: Union[str, Path],
        confidence: float = 0.25,
        iou: float = 0.45,
        device: str = "auto",
        allowed_classes: Optional[Iterable[str]] = None,
    ) -> None:
        from ultralytics import YOLO

        self.model_path = str(model_path)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.device = self._resolve_device(device)
        self.model = self._load_model(YOLO, Path(model_path))
        self.allowed_classes = set(allowed_classes or [])

        print(f"YOLO model: {self.model_path}")
        print(f"Device: {self.device}")
        if self.allowed_classes:
            print(f"Allowed classes: {sorted(self.allowed_classes)}")

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device and device != "auto":
            return device

        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass

        return "cpu"

    def _load_model(self, yolo_class, requested_path: Path):
        if requested_path.exists():
            return yolo_class(str(requested_path))

        if requested_path.name not in self.KNOWN_ULTRALYTICS_MODELS:
            raise FileNotFoundError(
                f"Модель не найдена: {requested_path}. "
                "Проверьте путь или положите файл модели в папку models/."
            )

        print(
            f"Модель {requested_path} не найдена. "
            f"Пробую загрузить стандартную Ultralytics-модель {requested_path.name}."
        )
        model = yolo_class(requested_path.name)

        downloaded_path = Path(requested_path.name)
        if requested_path.parent != Path(".") and downloaded_path.exists():
            requested_path.parent.mkdir(parents=True, exist_ok=True)
            copy2(downloaded_path, requested_path)
            self.model_path = str(requested_path)
            return yolo_class(str(requested_path))

        self.model_path = requested_path.name
        return model

    def track(self, frame: np.ndarray) -> list[Detection]:
        try:
            return self._track_on_device(frame, self.device)
        except Exception as exc:
            if self.device == "cpu":
                raise

            print(f"YOLO track на устройстве {self.device!r} не сработал: {exc}")
            print("Переключаюсь на CPU и продолжаю обработку.")
            self.device = "cpu"
            return self._track_on_device(frame, self.device)

    def _track_on_device(self, frame: np.ndarray, device: str) -> list[Detection]:
        results = self.model.track(
            frame,
            persist=True,
            conf=self.confidence,
            iou=self.iou,
            device=device,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        if not results:
            return []

        result = results[0]
        boxes_obj = getattr(result, "boxes", None)
        if boxes_obj is None or boxes_obj.xyxy is None:
            return []

        boxes = boxes_obj.xyxy.cpu().numpy()
        classes = boxes_obj.cls.cpu().numpy() if boxes_obj.cls is not None else np.zeros(len(boxes))
        confidences = boxes_obj.conf.cpu().numpy() if boxes_obj.conf is not None else np.zeros(len(boxes))

        if boxes_obj.id is not None:
            ids = boxes_obj.id.cpu().numpy()
        else:
            # Резервный вариант, если трекер не присвоил ID.
            ids = np.arange(len(boxes))

        detections: list[Detection] = []
        for box, track_id, cls_id, conf in zip(boxes, ids, classes, confidences):
            class_id = int(cls_id)
            class_name = self.model.names.get(class_id, str(class_id))

            if self.allowed_classes and class_name not in self.allowed_classes:
                continue

            x1, y1, x2, y2 = [int(value) for value in box]
            detections.append(
                Detection(
                    track_id=int(track_id),
                    class_id=class_id,
                    class_name=str(class_name),
                    confidence=float(conf),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

        return detections
