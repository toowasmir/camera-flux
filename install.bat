@echo off
rem An update that did not finish is taken back first; then this file is read again.
if exist "%~dp0.tools\backup\restore.ps1" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0.tools\backup\restore.ps1"
    if errorlevel 43 (pause & exit /b 1) else if errorlevel 42 ("%~f0" %*) else (pause & exit /b 1)
)
rem One line: cmd reads it whole, so an update may replace this file while it runs. 42 means success.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" %* & (if errorlevel 43 (pause & exit /b 1) else if errorlevel 42 (pause & exit /b 0) else (pause & exit /b 1))
