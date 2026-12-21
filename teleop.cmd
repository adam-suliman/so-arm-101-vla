@echo off
setlocal
cd /d "%~dp0"
title SO-101 TELEOP - Ctrl+C to stop
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo SO-101  /  Leader to follower  /  60 Hz  /  Ctrl+C to stop
echo Keep the arms in similar poses and clear the workspace.
".venv\Scripts\python.exe" -B scripts\so101.py teleoperate --stock --check-start
if errorlevel 1 pause
