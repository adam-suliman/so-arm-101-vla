@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
echo SO-101 / STS READ ONLY
".cache\teleop\venv\Scripts\python.exe" -B -X utf8 -u scripts\real_sts_limits.py %*
set "rc=%errorlevel%"
if "%~1"=="" pause
exit /b %rc%
