# Warehouse Vision — модуль технического зрения цифрового двойника склада

Python-модуль захватывает 3D-симуляцию склада AnyLogic из браузера, запускает детекцию объектов через YOLO11n и фиксирует движение грузовых единиц через контрольную зону. Результаты записываются в CSV и JSON для интеграции с цифровым двойником.

---

## Установка

### Шаг 1 — Установить Python

Нужен Python **3.9 или выше**.

- **Windows:** скачать с [python.org](https://www.python.org/downloads/) → при установке поставить галочку **"Add Python to PATH"**
- **macOS:** обычно уже установлен; если нет — `brew install python3`

Проверить:
```
python --version        # Windows
python3 --version       # macOS
```

---

### Шаг 2 — Создать виртуальное окружение

Открыть терминал в папке проекта (`warehouse_vision/`).

**Windows (cmd или PowerShell):**
```
python -m venv .venv
```

**macOS (Terminal):**
```bash
python3 -m venv .venv
```

---

### Шаг 3 — Активировать окружение

**Windows (cmd):**
```
.venv\Scripts\activate
```

**Windows (PowerShell):**
```
.venv\Scripts\Activate.ps1
```

> Если PowerShell выдаёт ошибку про политику выполнения скриптов:
> ```
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> После этого повторить активацию.

**macOS:**
```bash
source .venv/bin/activate
```

После активации в начале строки терминала появится `(.venv)`.

---

### Шаг 4 — Установить зависимости

```
pip install -U pip
pip install -r requirements.txt
```

Установка займёт 2–5 минут (скачивается PyTorch и Ultralytics).

---

## Запуск

**Перед запуском:** открыть AnyLogic и запустить симуляцию склада в браузере.

---

### macOS — быстрый старт

```bash
./run_chrome.sh
```

Скрипт сам активирует окружение и найдёт окно браузера с симуляцией автоматически.

---

### Windows — быстрый старт

Дважды кликнуть на `run_screen.bat`

или в терминале:
```
.venv\Scripts\activate
python main.py --source screen --region 100,100,1280,720
```

> На Windows автоматический поиск окна браузера недоступен.
> Нужно вручную указать координаты области экрана, где открыта симуляция AnyLogic.

---

### Как найти правильные координаты на Windows

1. Открыть симуляцию AnyLogic в браузере
2. Нажать `Win + Shift + S` (скриншот области) — навести на угол окна симуляции и запомнить координаты
3. Или использовать встроенный инструмент:

```
.venv\Scripts\activate
python main.py --capture-test --source screen --region 0,0,1920,1080
```

Кадр сохранится в `output/screenshots/`. Если в нём видна вся симуляция — координаты подходят.
Если нужно обрезать — подбери `x,y,ширина,высота` под положение окна браузера.

**Пример** для окна браузера на весь экран 1920×1080:
```
python main.py --source screen --region 0,0,1920,1080
```

---

### macOS — дополнительная настройка (если run_chrome.sh не работает)

Разрешить запись экрана:
```
System Settings → Privacy & Security → Screen Recording
```
Включить доступ для Terminal / VS Code / PyCharm (смотря откуда запускаешь).

Затем запустить через область экрана:
```bash
source .venv/bin/activate
python main.py --source screen --region 0,60,1280,780
```

---

## Горячие клавиши в окне

| Клавиша | Действие |
|---|---|
| `Q` | Выход |
| `S` | Сохранить скриншот |
| `R` | Сбросить счётчики и треки |
| `P` | Пауза / продолжить |

---

## Результаты

После работы в папке `output/` появятся:

| Файл | Содержимое |
|---|---|
| `events/events.csv` | Журнал событий: поступление / отгрузка товаров |
| `events/events.json` | То же в формате JSON |
| `events/latest_event.json` | Последнее событие (для интеграции с двойником) |
| `detections/detections.csv` | Все детекции с координатами и уверенностью |
| `videos/annotated_simulation.mp4` | Видео с рамками и счётчиками |
| `screenshots/` | Скриншоты, сохранённые клавишей S |

---

## Настройка (`config/settings.yaml`)

Ключевые параметры:

```yaml
model:
  path: "models/warehouse_yolo11n.pt"  # путь к модели
  confidence: 0.20                      # порог уверенности (0.0–1.0)
  device: "auto"                        # auto / cpu / mps / 0 (CUDA)
  allowed_classes: ["load_unit"]        # учитывать только класс грузовой единицы

vision:
  scene_roi:                            # область сцены без верхнего и нижнего UI AnyLogic
    enabled: true
    x1_percent: 0.00
    y1_percent: 0.10
    x2_percent: 1.00
    y2_percent: 0.74
  activity_filter:                      # отсекает неподвижные ящики на стеллажах
    enabled: true
    lookback_frames: 8
    min_motion_pixels: 10
    keep_active_frames: 18
    stale_frames: 120
  control_zone:                         # зона контроля (доли от размера кадра)
    x1_percent: 0.12
    y1_percent: 0.28
    x2_percent: 0.86
    y2_percent: 0.90
    event_lines:                        # явные линии учета вместо случайной линии по центру
      - name: "incoming_gate"
        orientation: "vertical"
        position_percent: 0.43
        start_percent: 0.35
        end_percent: 0.88
        direction_positive: "in"
        direction_negative:
      - name: "outgoing_gate"
        orientation: "vertical"
        position_percent: 0.62
        start_percent: 0.35
        end_percent: 0.88
        direction_positive:
        direction_negative: "out"
  line_orientation: "vertical"          # vertical / horizontal
  direction_positive: "in"             # направление = поступление
  direction_negative: "out"            # направление = отгрузка

runtime:
  max_fps: 20                           # ограничение FPS обработки
```

---

## Структура проекта

```
warehouse_vision/
├── main.py                  — точка входа
├── requirements.txt         — зависимости Python
├── run_chrome.sh            — быстрый запуск (macOS)
├── run_screen.bat           — быстрый запуск (Windows)
├── config/
│   └── settings.yaml        — все настройки
├── models/
│   └── warehouse_yolo11n.pt — обученная модель YOLO11n
├── src/                     — исходный код модулей
├── dataset/                 — датасет YOLO (для дообучения)
├── notebooks/               — ноутбук для обучения в Google Colab
├── scripts/                 — утилиты: разметка, сплит, упаковка
└── output/                  — результаты (создаётся при первом запуске)
```

---

## Модель

YOLO11n дообучена на 516 кадрах из 3D-симуляции AnyLogic. В таблице указаны значения лучшей эпохи по mAP50 (epoch 49).

| Метрика | Значение |
|---|---|
| mAP50 | 97.82% |
| mAP50-95 | 84.21% |
| Precision | 96.24% |
| Recall | 90.10% |

Класс: `load_unit` — грузовые единицы (погрузчики с грузом, грузовые машины).
