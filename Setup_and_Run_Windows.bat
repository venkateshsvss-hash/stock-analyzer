@echo off
cd /d "%~dp0"
call "%~dp0install_deps_windows.bat"
if errorlevel 1 exit /b 1

echo Starting Stock Analyzer Pro Live API Bridge & HTML App on port 8502...
start "Stock API Bridge (Port 8502)" ".venv\Scripts\python.exe" api_server.py 8502
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8502/"

echo Starting Streamlit Dashboard on port 8501 (http://localhost:8501)...
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless=false
pause
