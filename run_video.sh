#!/bin/bash
cd "$(dirname "$0")" || exit 1
VENV_PY="$PWD/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "Python окружение не найдено: $VENV_PY"
  echo "Создайте его командой: python3 -m venv .venv"
  exit 1
fi
"$VENV_PY" main.py --source video --input input/videos/test.mp4
