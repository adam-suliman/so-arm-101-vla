@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=2"
set "PYTHONPATH=%CD%\.cache\simv4-extra;%CD%;%CD%\scripts"
".cache\policy-env\Scripts\python.exe" -B -u -X utf8 scripts\simv4_demo.py %*
set "status=%ERRORLEVEL%"
popd
exit /b %status%
