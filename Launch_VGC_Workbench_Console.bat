@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
set "SCRIPT=%~dp0scripts\launch_app.py"

if not exist "%PY%" (
    echo [ERROR] Project virtual environment (.venv) not found in %~dp0
    pause
    exit /b 1
)

"%PY%" "%SCRIPT%" --no-gui
if errorlevel 1 (
    echo.
    echo Program exited with an error. Press any key to close...
    pause >nul
)
