#!/bin/bash
cd "$(dirname "$0")" || exit 1
source .venv/bin/activate
python main.py --source screen --region 100,100,1280,720 --capture-test
