@echo off
cd /d "%~dp0"
call .venv\Scripts\activate
python main.py --source screen --region 100,100,1280,720
pause
