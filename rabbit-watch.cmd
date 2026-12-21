@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
echo SO-101 / Wrist camera + YOLO26s. No motors.
".cache\teleop\venv\Scripts\python.exe" -B -X utf8 -u scripts\real_watch.py %*
exit /b %errorlevel%
