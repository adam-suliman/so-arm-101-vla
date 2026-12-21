@echo off
setlocal
cd /d "%~dp0"
title SO-101 / YOLO + SmolVLA
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo SO-101 / YOLO to SmolVLA Extended 12500 / One attempt
echo Keep the work area clear and the power switch within reach.
echo Hold Space to move, release to pause, Esc to stop.
".cache\teleop\venv\Scripts\python.exe" -B -X utf8 -u scripts\real_ik_area.py --vla --count 1 --run
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
exit /b %rc%
