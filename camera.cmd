@echo off
setlocal
cd /d "%~dp0"
title SO-101 CAMERA - Close Rerun or Ctrl+C to stop
set PYTHONUTF8=1
set RERUN_ANALYTICS_ENABLED=false
".venv\Scripts\python.exe" -B -u scripts\so101.py preview
if errorlevel 1 pause
