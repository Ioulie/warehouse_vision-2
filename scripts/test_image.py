"""Запустить YOLO на одном изображении и сохранить результат с рамками."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
from ultralytics import YOLO
from src.utils.config_loader import deep_get, load_config

config = load_config("config/settings.yaml")
model_path = deep_get(config, "model.path", "models/warehouse_yolo11n.pt")
confidence = deep_get(config, "model.confidence", 0.20)

image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("input/test_frames/test_scene.jpg")
if not image_path.exists():
    raise SystemExit(f"Изображение не найдено: {image_path}")

model = YOLO(model_path)
results = model.predict(str(image_path), conf=confidence, iou=0.45, verbose=False)

frame = cv2.imread(str(image_path))
detections = []
for r in results:
    if r.boxes is None:
        continue
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        detections.append((x1, y1, x2, y2, conf))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"load_unit {conf:.2f}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

out_path = Path("output/screenshots/test_inference.png")
cv2.imwrite(str(out_path), frame)

print(f"Найдено объектов: {len(detections)}")
for i, (x1, y1, x2, y2, conf) in enumerate(sorted(detections, key=lambda d: -d[4]), 1):
    print(f"  {i}. conf={conf:.3f}  box=({x1},{y1})-({x2},{y2})")
print(f"Результат: {out_path}")
