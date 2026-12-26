#!/bin/bash
# One-click macOS launcher for HTML App + Live Python API Bridge (port 8502).
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/install_deps_mac.sh" || {
    echo "Press Enter to exit..."
    read -r
    exit 1
}

pkill -f "python.*api_server\.py" 2>/dev/null || true
echo "Starting Stock Analyzer Pro Live API Bridge & HTML App on port 8502..."
nohup "$PYTHON_BIN" "$APP_DIR/api_server.py" 8502 >"$APP_DIR/stock_api_8502.log" 2>&1 &
sleep 1
echo "Opening http://127.0.0.1:8502/ in default browser..."
open "http://127.0.0.1:8502/"
echo "Running! Logs & Wi-Fi IP for iPad/mobile are saved in $APP_DIR/stock_api_8502.log"
