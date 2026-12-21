@echo off
setlocal
cd /d "%~dp0"
title SO-101 / YOLO + IK
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set "PY=.cache\teleop\venv\Scripts\python.exe"
if /i "%~1"=="resume" goto resume
if not "%~2"=="" goto usage
if /i "%~1"=="check" (
    "%PY%" -B -X utf8 scripts\real_ik_area.py --count 3
    exit /b
)
if /i "%~1"=="view" goto view
if not "%~1"=="" goto usage
echo SO-101 / 3 placements / Empty gripper, clear path, power switch in reach.
echo Space to move, release to pause, Esc to abort. Use rabbit-ik.cmd view for overview only.
"%PY%" -B -X utf8 scripts\real_ik_area.py --count 3 --run
goto done
:resume
if "%~2"=="" goto usage
if not "%~3"=="" goto usage
echo SO-101 / Resume only if still holding the rabbit. Keep the path clear.
echo Hold Space to move, release to pause, Esc to abort.
"%PY%" -B -X utf8 -u scripts\resume_real_ik_lift.py --source "%~2" --run
goto done
:view
echo SO-101 / Return to overview only. Confirm empty gripper and clear path, then hold Space.
"%PY%" -B -X utf8 scripts\real_ik_area.py --view-only --run
:done
if errorlevel 1 pause
exit /b
:usage
echo Usage: rabbit-ik.cmd [view^|check^|resume pick-ID]
exit /b 2
