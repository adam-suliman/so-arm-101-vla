@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PY=.cache\teleop\venv\Scripts\python.exe"
if /i "%~1"=="check" (
  "%PY%" -B -X utf8 -u scripts\real_slots.py --check "%~2"
  exit /b
)
set "MODE=RTC"
set "FLAGS="
if /i "%~1"=="sync" (
  set "MODE=SYNC"
  set "FLAGS=--sync"
) else if /i not "%~1"=="rtc" if not "%~1"=="" exit /b 2
echo SO-101 / YOLO26s + SmolVLA slots-4 %MODE%. Empty gripper and clear path. Hold Space, release to pause, Esc to stop.
"%PY%" -B -X utf8 -u scripts\real_slots.py --pilot %FLAGS%
if errorlevel 1 pause
