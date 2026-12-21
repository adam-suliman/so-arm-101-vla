@echo off
setlocal
call "%~dp0rabbit-sim.cmd" --gui
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
