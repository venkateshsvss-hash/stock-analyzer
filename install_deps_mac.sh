#!/bin/bash
# Shared macOS / Linux virtual environment & dependency bootstrap helper.
# Sources cleanly so launcher scripts share one dependency setup path.

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR" || return 1

export PATH="/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/Current/bin:$PATH"

if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 is not installed or not in PATH."
    echo "Install Python 3.10+ from https://www.python.org/downloads/ (or 'brew install python') and retry."
    return 1
fi

VENV_DIR="$APP_DIR/.venv"
PYTHON_BIN="$VENV_DIR/bin/python3"
DEPS_MARKER="$VENV_DIR/.deps_installed"

if [ ! -x "$PYTHON_BIN" ]; then
    echo "Creating isolated Python virtual environment in .venv..."
    python3 -m venv "$VENV_DIR" || {
        echo "ERROR: Failed to create virtual environment."
        return 1
    }
fi

if [ ! -f "$DEPS_MARKER" ]; then
    echo "Installing required Python packages from requirements.txt (first-time setup)..."
    "$PYTHON_BIN" -m pip install --upgrade pip || {
        echo "ERROR: Failed to upgrade pip."
        return 1
    }
    "$PYTHON_BIN" -m pip install -r "$APP_DIR/requirements.txt" || {
        echo "ERROR: Failed to install dependencies. Check your internet connection and retry."
        return 1
    }
    touch "$DEPS_MARKER"
fi

export PYTHON_BIN
export APP_DIR
