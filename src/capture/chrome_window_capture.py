from __future__ import annotations

from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

from src.capture.screen_capture import CaptureFrame, ScreenRegionCapture


def list_visible_windows(include_all: bool = False) -> list[dict]:
    """Возвращает список видимых окон macOS через Quartz.

    На Windows/Linux функция вернет пустой список, потому что проект ориентирован
    на запуск AnyLogic/Chrome на macOS.
    """
    try:
        import Quartz  # type: ignore
    except Exception:
        return []

    if include_all:
        options = Quartz.kCGWindowListOptionAll
    else:
        options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []

    result: list[dict] = []
    for window in windows:
        owner = window.get("kCGWindowOwnerName", "") or ""
        title = window.get("kCGWindowName", "") or ""
        bounds = window.get("kCGWindowBounds", {}) or {}
        layer = window.get("kCGWindowLayer", 0)

        width = int(bounds.get("Width", 0))
        height = int(bounds.get("Height", 0))
        if layer != 0 or width < 100 or height < 100:
            continue

        result.append({
            "id": int(window.get("kCGWindowNumber", 0)),
            "owner": str(owner),
            "title": str(title),
            "x": int(bounds.get("X", 0)),
            "y": int(bounds.get("Y", 0)),
            "width": width,
            "height": height,
        })

    return result


def find_window_info(keywords: Iterable[str]) -> Optional[dict]:
    keywords_lower = [item.lower() for item in keywords if item]
    best_window = None
    best_score = 0
    ignored_titles = {
        "anylogic simulation vision",
    }

    for include_all in (False, True):
        windows = list_visible_windows(include_all=include_all)

        for window in windows:
            haystack = f"{window.get('owner', '')} {window.get('title', '')}".lower()
            title = str(window.get("title", "")).lower()
            if title in ignored_titles:
                continue

            matched = [keyword for keyword in keywords_lower if keyword in haystack]
            if not matched:
                continue

            score = sum(len(keyword) for keyword in matched)
            if "simulation" in title:
                score += 50
            if "distribution center" in title:
                score += 50
            if "anylogic" in title:
                score += 25
            if include_all:
                score -= 5

            if score > best_score:
                best_window = window
                best_score = score

        if best_window is not None:
            return best_window

    return best_window


def find_window_region(keywords: Iterable[str]) -> Optional[dict[str, int]]:
    window = find_window_info(keywords)
    if window is None:
        return None

    return {
        "x": int(window["x"]),
        "y": int(window["y"]),
        "width": int(window["width"]),
        "height": int(window["height"]),
    }


class ChromeWindowCapture:
    def __init__(self, keywords: Iterable[str], fallback_region: dict[str, int]) -> None:
        self.source_name = "anylogic_chrome"
        self.window_id: Optional[int] = None
        self._quartz = None
        self._warned_quartz_fallback = False

        window = find_window_info(keywords)
        if window is None:
            print("Окно Chrome/AnyLogic не найдено. Используется fallback_region из настроек.")
            region = fallback_region
        else:
            region = {
                "x": int(window["x"]),
                "y": int(window["y"]),
                "width": int(window["width"]),
                "height": int(window["height"]),
            }
            self.window_id = int(window.get("id", 0) or 0)
            print(f"Найдено окно для захвата: {region}")

            try:
                import Quartz  # type: ignore

                self._quartz = Quartz
            except Exception:
                self._quartz = None

        self.detected_region = region
        self._fallback_capture = ScreenRegionCapture(region=region, source_name=self.source_name)

    def read(self) -> Tuple[bool, Optional[CaptureFrame]]:
        if self._quartz is None or not self.window_id:
            return self._fallback_capture.read()

        try:
            image = self._quartz.CGWindowListCreateImage(
                self._quartz.CGRectNull,
                self._quartz.kCGWindowListOptionIncludingWindow,
                self.window_id,
                self._quartz.kCGWindowImageBoundsIgnoreFraming,
            )
            if image is None:
                raise RuntimeError("CGWindowListCreateImage вернул пустое изображение")

            width = self._quartz.CGImageGetWidth(image)
            height = self._quartz.CGImageGetHeight(image)
            bytes_per_row = self._quartz.CGImageGetBytesPerRow(image)
            provider = self._quartz.CGImageGetDataProvider(image)
            data = self._quartz.CGDataProviderCopyData(provider)

            frame = np.frombuffer(bytes(data), dtype=np.uint8)
            frame = frame.reshape((height, bytes_per_row // 4, 4))[:, :width, :]
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            return True, CaptureFrame(frame=frame, source_name=self.source_name)
        except Exception as exc:
            if not self._warned_quartz_fallback:
                print(f"Quartz-захват окна недоступен: {exc}. Перехожу на захват области экрана.")
                self._warned_quartz_fallback = True
            return self._fallback_capture.read()

    def release(self) -> None:
        self._fallback_capture.release()
