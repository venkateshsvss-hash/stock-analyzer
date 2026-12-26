@echo off
cd /d "%~dp0"
call "%~dp0install_deps_windows.bat"
if errorlevel 1 exit /b 1

echo Starting Stock Analyzer Pro Live API Bridge & HTML App on port 8502...
start "Stock API Bridge (Port 8502)" ".venv\Scripts\python.exe" api_server.py 8502
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8502/"
echo Live at http://127.0.0.1:8502/
echo Keep the "Stock API Bridge (Port 8502)" window open while using the app.
pause
