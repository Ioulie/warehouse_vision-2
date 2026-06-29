from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import cv2

from src.capture.chrome_window_capture import ChromeWindowCapture, list_visible_windows
from src.capture.screen_capture import ScreenRegionCapture
from src.capture.video_file_capture import CameraCapture, VideoFileCapture
from src.events.event_manager import EventManager
from src.ui.visualizer import Visualizer
from src.utils.config_loader import deep_get, load_config
from src.utils.file_utils import ensure_dir, parse_region, timestamp_for_filename
from src.utils.fps_counter import FPSCounter
from src.vision.activity_filter import ActivityFilter
from src.vision.detector import YOLODetector
from src.vision.zone_detector import PresenceCounter, ZoneDetector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="YOLO11n-модуль технического зрения для анализа 3D-симуляции склада AnyLogic."
    )
    parser.add_argument("--config", default="config/settings.yaml", help="Путь к YAML-настройкам")
    parser.add_argument(
        "--source",
        default=None,
        help="Источник: screen, chrome, video, camera или путь к видеофайлу",
    )
    parser.add_argument("--region", default=None, help="Область экрана: x,y,width,height")
    parser.add_argument("--input", default=None, help="Путь к видеофайлу для режима video")
    parser.add_argument("--camera-index", default=0, type=int, help="Индекс камеры для режима camera")
    parser.add_argument("--model", default=None, help="Путь к модели YOLO, например yolo11n.pt")
    parser.add_argument("--conf", default=None, type=float, help="Порог уверенности YOLO")
    parser.add_argument("--output", default=None, help="Папка для результатов")
    parser.add_argument("--no-window", action="store_true", help="Не показывать окно OpenCV")
    parser.add_argument("--no-video", action="store_true", help="Не сохранять размеченное видео")
    parser.add_argument("--max-frames", default=0, type=int, help="Остановиться после N кадров. 0 = без ограничения")
    parser.add_argument(
        "--capture-test",
        action="store_true",
        help="Сохранить один кадр из выбранного источника и выйти без запуска YOLO",
    )
    parser.add_argument("--list-windows", action="store_true", help="Показать найденные окна macOS и выйти")
    return parser


def resize_frame(frame, resize_width: Optional[int]):
    if not resize_width or resize_width <= 0:
        return frame
    height, width = frame.shape[:2]
    if width <= resize_width:
        return frame
    scale = resize_width / width
    new_width = int(resize_width)
    new_height = int(height * scale)
    if new_width % 2:
        new_width -= 1
    if new_height % 2:
        new_height -= 1
    new_size = (max(2, new_width), max(2, new_height))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def crop_frame(frame, roi_config: Optional[dict]):
    if not roi_config or not bool(roi_config.get("enabled", False)):
        return frame

    height, width = frame.shape[:2]

    def coord(percent_key: str, absolute_key: str, size: int, default: int) -> int:
        if percent_key in roi_config:
            return int(size * float(roi_config[percent_key]))
        if absolute_key in roi_config:
            return int(roi_config[absolute_key])
        return default

    x1 = coord("x1_percent", "x1", width, 0)
    y1 = coord("y1_percent", "y1", height, 0)
    x2 = coord("x2_percent", "x2", width, width)
    y2 = coord("y2_percent", "y2", height, height)

    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))

    return frame[y1:y2, x1:x2]


def prepare_video_frame(frame, video_size=None):
    height, width = frame.shape[:2]
    even_width = width - (width % 2)
    even_height = height - (height % 2)
    video_frame = frame[:even_height, :even_width]

    if video_size is not None and (video_frame.shape[1], video_frame.shape[0]) != video_size:
        video_frame = cv2.resize(video_frame, video_size, interpolation=cv2.INTER_AREA)

    return video_frame


def normalize_source(source) -> str:
    value = str(source).strip()
    aliases = {
        "screen_region": "screen",
        "screen-region": "screen",
        "chrome_window": "chrome",
        "chrome-window": "chrome",
        "video_file": "video",
        "video-file": "video",
    }
    return aliases.get(value, value)


def build_capture(args, config):
    source_raw = args.source or deep_get(config, "capture.source_type", "screen")
    source = normalize_source(source_raw)

    if source not in {"screen", "chrome", "video", "camera"} and Path(str(source_raw)).exists():
        return VideoFileCapture(source_raw)

    if source == "video":
        if not args.input:
            raise ValueError("Для --source video нужно указать --input input/videos/file.mp4")
        return VideoFileCapture(args.input)

    if source == "camera":
        return CameraCapture(args.camera_index)

    fallback_region = deep_get(
        config,
        "capture.fallback_region",
        {"x": 100, "y": 100, "width": 1280, "height": 720},
    )

    if source == "chrome":
        keywords = deep_get(config, "capture.window_title_keywords", ["AnyLogic", "Chrome"])
        return ChromeWindowCapture(keywords=keywords, fallback_region=fallback_region)

    if args.region:
        region = parse_region(args.region)
    else:
        region = fallback_region

    return ScreenRegionCapture(region=region)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_windows:
        windows = list_visible_windows()
        if not windows:
            print("Окна не найдены или Quartz недоступен.")
            return
        for idx, window in enumerate(windows, start=1):
            print(
                f"{idx:03d}. owner={window['owner']!r} title={window['title']!r} "
                f"region={window['x']},{window['y']},{window['width']},{window['height']}"
            )
        return

    config = load_config(args.config)

    model_path = args.model or deep_get(config, "model.path", "yolo11n.pt")
    confidence = args.conf if args.conf is not None else deep_get(config, "model.confidence", 0.25)
    iou = deep_get(config, "model.iou", 0.45)
    device = deep_get(config, "model.device", "auto")
    allowed_classes = deep_get(config, "model.allowed_classes", [])

    output_root = Path(args.output or deep_get(config, "output.root", "output"))
    ensure_dir(output_root)
    ensure_dir(output_root / "events")
    ensure_dir(output_root / "detections")
    ensure_dir(output_root / "videos")
    ensure_dir(output_root / "screenshots")

    save_video = bool(deep_get(config, "output.save_video", True)) and not args.no_video
    show_window = bool(deep_get(config, "output.show_window", True)) and not args.no_window
    save_events_csv = bool(deep_get(config, "output.save_events_csv", True))
    save_events_json = bool(deep_get(config, "output.save_events_json", True))
    save_detections = bool(deep_get(config, "output.save_detections_csv", True))
    resize_width = int(deep_get(config, "runtime.resize_width", 1280) or 0)
    scene_roi = deep_get(config, "vision.scene_roi", {})
    activity_filter = ActivityFilter(deep_get(config, "vision.activity_filter", {}))
    max_fps = float(deep_get(config, "runtime.max_fps", 20) or 0)
    start_stock = int(deep_get(config, "runtime.start_stock", 0) or 0)

    capture = build_capture(args, config)

    if args.capture_test:
        try:
            ok, capture_frame = capture.read()
            if not ok or capture_frame is None:
                raise RuntimeError("Кадр недоступен. Проверьте source/region и разрешение Screen Recording.")

            frame = resize_frame(capture_frame.frame, resize_width)
            frame = crop_frame(frame, scene_roi)
            screenshot_path = output_root / "screenshots" / f"capture_test_{timestamp_for_filename()}.png"
            cv2.imwrite(str(screenshot_path), frame)
            height, width = frame.shape[:2]
            print(f"Тестовый кадр сохранен: {screenshot_path}")
            print(f"Источник: {capture_frame.source_name}; размер кадра: {width}x{height}")
        finally:
            capture.release()
        return

    detector = YOLODetector(
        model_path=model_path,
        confidence=confidence,
        iou=iou,
        device=device,
        allowed_classes=allowed_classes,
    )

    visualizer = Visualizer()
    fps_counter = FPSCounter()

    video_writer = None
    video_size = None
    zone_detector = None
    paused = False
    last_frame = None
    frame_number = 0
    min_frame_interval = 1.0 / max_fps if max_fps > 0 else 0.0

    video_filename = deep_get(config, "output.video_filename", "annotated_simulation.mp4")
    video_path = output_root / "videos" / str(video_filename)

    print("Запуск обработки. Горячие клавиши: Q — выход, S — скриншот, R — сброс, P — пауза.")

    try:
        with EventManager(
            output_root,
            start_stock=start_stock,
            save_events_csv=save_events_csv,
            save_events_json=save_events_json,
            save_detections=save_detections,
        ) as event_manager:
            while True:
                loop_start = time.perf_counter()

                if not paused:
                    ok, capture_frame = capture.read()
                    if not ok or capture_frame is None:
                        print("Поток завершен или кадр недоступен.")
                        break

                    frame = resize_frame(capture_frame.frame, resize_width)
                    frame = crop_frame(frame, scene_roi)
                    last_frame = frame.copy()
                    frame_number += 1
                    source_name = capture_frame.source_name

                    if zone_detector is None:
                        height, width = frame.shape[:2]
                        counting_mode = str(deep_get(config, "vision.counting_mode", "presence")).lower()
                        if counting_mode == "presence":
                            zone_detector = PresenceCounter(
                                zone_config=deep_get(config, "vision.control_zone", {}),
                                frame_width=width,
                                frame_height=height,
                                confirm_frames=deep_get(config, "vision.presence.confirm_frames", 3),
                                absent_frames=deep_get(config, "vision.presence.absent_frames", 15),
                            )
                        else:
                            zone_detector = ZoneDetector(
                                zone_config=deep_get(config, "vision.control_zone", {}),
                                frame_width=width,
                                frame_height=height,
                                line_orientation=deep_get(config, "vision.line_orientation", "vertical"),
                                direction_positive=deep_get(config, "vision.direction_positive", "in"),
                                direction_negative=deep_get(config, "vision.direction_negative", "out"),
                                event_cooldown_frames=deep_get(config, "vision.event_cooldown_frames", 45),
                            )

                    detections = detector.track(frame)
                    active_detections = activity_filter.update(detections, frame_number)
                    event_manager.update_recognized(len(active_detections))

                    for detection in active_detections:
                        event_manager.record_detection(frame_number, detection, source_name)

                    for event in zone_detector.update(active_detections, frame_number):
                        row = event_manager.record_event(frame_number, event, source_name)
                        print(
                            f"EVENT frame={row['frame']} class={row['object_class']} "
                            f"direction={row['direction']} stock={row['warehouse_stock']}"
                        )

                    fps = fps_counter.update()
                    annotated = visualizer.draw(
                        frame=frame,
                        detections=active_detections,
                        zone=zone_detector.zone,
                        event_manager=event_manager,
                        fps=fps,
                        paused=paused,
                    )
                else:
                    if last_frame is None or zone_detector is None:
                        time.sleep(0.05)
                        continue
                    fps = fps_counter.update()
                    annotated = visualizer.draw(
                        frame=last_frame,
                        detections=[],
                        zone=zone_detector.zone,
                        event_manager=event_manager,
                        fps=fps,
                        paused=paused,
                    )

                if save_video:
                    video_frame = prepare_video_frame(annotated, video_size)
                    if video_writer is None:
                        height, width = video_frame.shape[:2]
                        video_size = (width, height)
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        video_writer = cv2.VideoWriter(str(video_path), fourcc, 20.0, video_size)
                    video_writer.write(video_frame)

                key = 255
                if show_window:
                    key = visualizer.show(annotated)

                if key in {ord("q"), ord("Q"), 27}:
                    break
                if key in {ord("p"), ord("P")}:
                    paused = not paused
                if key in {ord("r"), ord("R")}:
                    event_manager.reset_counters()
                    activity_filter.reset()
                    if zone_detector is not None:
                        zone_detector.reset()
                    print("Счетчики и треки зоны контроля сброшены.")
                if key in {ord("s"), ord("S")}:
                    screenshot_path = output_root / "screenshots" / f"screenshot_{timestamp_for_filename()}.png"
                    cv2.imwrite(str(screenshot_path), annotated)
                    print(f"Скриншот сохранен: {screenshot_path}")

                if args.max_frames > 0 and frame_number >= args.max_frames:
                    print(f"Достигнут лимит кадров: {args.max_frames}")
                    break

                if min_frame_interval > 0:
                    elapsed = time.perf_counter() - loop_start
                    if elapsed < min_frame_interval:
                        time.sleep(min_frame_interval - elapsed)

    except KeyboardInterrupt:
        print("Остановка пользователем.")

    finally:
        capture.release()
        if video_writer is not None:
            video_writer.release()
            print(f"Видео сохранено: {video_path}")
        cv2.destroyAllWindows()
        print(f"Готово. События: {output_root / 'events' / 'events.csv'}")


if __name__ == "__main__":
    main()
