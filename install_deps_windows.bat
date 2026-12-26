@echo off
cd /d "%~dp0"

set "SYS_PY="
py -3 --version >nul 2>nul
if not errorlevel 1 (
    set "SYS_PY=py -3"
    goto :found_py
)

python --version >nul 2>nul
if not errorlevel 1 (
    set "SYS_PY=python"
    goto :found_py
)

echo ERROR: Python 3 was not found in PATH.
echo Install Python 3.10+ from https://www.python.org/downloads/windows/
echo IMPORTANT: Check "Add python.exe to PATH" during installation, then retry.
pause
exit /b 1

:found_py
if exist ".venv\Scripts\python.exe" goto :check_deps
echo Creating isolated Python virtual environment in .venv...
%SYS_PY% -m venv .venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment.
    pause
    exit /b 1
)

:check_deps
if exist ".venv\.deps_installed" exit /b 0
echo Installing required Python packages from requirements.txt (first-time setup)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: Failed to upgrade pip.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies. Check your internet connection and retry.
    pause
    exit /b 1
)
type nul > ".venv\.deps_installed"
exit /b 0
