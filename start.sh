#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: python3 is required. Install Python 3.10+ and re-run ./start.sh" >&2
  exit 1
fi

if [ ! -d ".venv" ]; then
  if ! "$PYTHON_BIN" -m venv --help >/dev/null 2>&1; then
    echo "Error: Python's venv module is missing." >&2
    echo "On Debian/Ubuntu, install it with: sudo apt update && sudo apt install -y python3-venv" >&2
    exit 1
  fi
  echo "Creating virtual environment in .venv..."
  if ! "$PYTHON_BIN" -m venv .venv; then
    echo "Error: Failed to create .venv." >&2
    echo "On Debian/Ubuntu, try: sudo apt update && sudo apt install -y python3-venv" >&2
    exit 1
  fi
  echo "Installing dependencies..."
  .venv/bin/pip install --upgrade pip -q
  .venv/bin/pip install -r requirements.txt -q
fi

exec .venv/bin/python -m src.main "$@"
