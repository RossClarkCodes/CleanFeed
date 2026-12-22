@echo off
setlocal
set "PYTHONPATH=%~dp0src"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Install the project environment using the steps in README.md.
  pause
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -m cleanfeed.app %*
if errorlevel 1 pause
