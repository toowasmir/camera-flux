@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo camera-flux environment was not found at:
    echo   "%PY%"
    echo Follow the install steps in README.md to create .venv and install dependencies.
    pause
    exit /b 1
)

"%PY%" -c "import camera_flux.ui" >nul 2>nul
if errorlevel 1 (
    echo camera-flux environment is incomplete.
    echo Follow the install steps in README.md to install dependencies into .venv.
    pause
    exit /b 1
)

"%PY%" -m camera_flux.ui
if errorlevel 1 pause
