@echo off
setlocal
cd /d "%~dp0"

set "PYW=%~dp0.venv\Scripts\pythonw.exe"
set "PY=%~dp0.venv\Scripts\python.exe"
set "SCRIPT=%~dp0scripts\launch_app.py"

if exist "%PYW%" (
    start "" "%PYW%" "%SCRIPT%"
    exit /b 0
)

if exist "%PY%" (
    start "" "%PY%" "%SCRIPT%"
    exit /b 0
)

echo [ERROR] Project virtual environment (.venv) not found in %~dp0
pause
exit /b 1
