#!/bin/bash
cd "$(dirname "$0")" || exit 1
VENV_PY="$PWD/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "Python окружение не найдено: $VENV_PY"
  echo "Создайте его командой: python3 -m venv .venv"
  exit 1
fi
# Сцена с цветными ящиками -> модель boxes_color (box_red/yellow/blue/green).
"$VENV_PY" main.py --config config/settings_boxes_color.yaml --source chrome "$@"
