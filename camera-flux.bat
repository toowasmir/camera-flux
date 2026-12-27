@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
rem An update that did not finish is taken back first; then this file is read again.
if exist "%~dp0.tools\backup\restore.ps1" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0.tools\backup\restore.ps1"
    if errorlevel 43 (pause & exit /b 1) else if errorlevel 42 ("%~f0" %*) else (pause & exit /b 1)
)
set "PY=%~dp0.venv\Scripts\python.exe"
set "PYW=%~dp0.venv\Scripts\pythonw.exe"

if not exist "%PYW%" goto missing
if exist "%~dp0.venv\camera-flux.installing" goto missing
"%PY%" -c "import camera_flux.ui" >nul 2>nul
if errorlevel 1 goto missing
rem pythonw: no black window. Errors at the start are shown in a message box.
start "" "%PYW%" -m camera_flux.ui
exit /b 0

:missing
echo camera-flux is not installed completely.
echo Double-click install.bat in this folder, then start camera-flux again.
pause
exit /b 1
