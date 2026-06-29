from __future__ import annotations

from pathlib import Path
from typing import Union


def get_anylogic_event_files(output_root: Union[str, Path]) -> dict[str, Path]:
    """Возвращает файлы, которые можно использовать как входные данные AnyLogic.

    AnyLogic может читать `events.csv` как журнал событий или `latest_event.json`
    как последнее зафиксированное событие движения товара.
    """
    root = Path(output_root)
    return {
        "events_csv": root / "events" / "events.csv",
        "events_json": root / "events" / "events.json",
        "latest_event_json": root / "events" / "latest_event.json",
    }
