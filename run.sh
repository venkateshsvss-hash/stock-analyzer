#!/bin/bash
# Starts both the Live API Bridge / HTML App (port 8502) and Streamlit Dashboard (port 8501).
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/install_deps_mac.sh" || {
    echo "Press Enter to exit..."
    read -r
    exit 1
}

pkill -f "python.*api_server\.py" 2>/dev/null || true

echo "Starting Stock Analyzer Pro Live API Bridge & HTML App on port 8502..."
"$PYTHON_BIN" "$APP_DIR/api_server.py" 8502 >"$APP_DIR/stock_api_8502.log" 2>&1 &
API_PID=$!

cleanup() {
    if kill -0 "$API_PID" 2>/dev/null; then
        echo ""
        echo "Stopping Live API Bridge (PID $API_PID)..."
        kill "$API_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

sleep 1
echo "HTML App URL: http://127.0.0.1:8502/"
if [ -f "$APP_DIR/stock_api_8502.log" ]; then
    cat "$APP_DIR/stock_api_8502.log"
fi

if command -v open >/dev/null 2>&1; then
    open "http://127.0.0.1:8502/" 2>/dev/null || true
elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://127.0.0.1:8502/" 2>/dev/null || true
fi

echo "Starting Streamlit Dashboard on port 8501 (http://localhost:8501)..."
"$PYTHON_BIN" -m streamlit run "$APP_DIR/app.py" --server.port 8501 --server.headless=false
