#!/bin/bash
set -eu
cd "$(dirname "$0")"
usage() {
    echo "Usage: bash mac-studio.sh {setup|run|benchmark}" >&2
    exit 2
}
[[ $# == 1 ]] || usage
case "$1" in setup|run|benchmark) ;; *) usage ;; esac
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "Open Terminal natively on an Apple Silicon Mac to use this launcher." >&2
    exit 1
fi
python=.venv-mac/bin/python
if [[ "$1" == setup ]]; then
    if [[ ! -x "$python" ]]; then
        if ! command -v python3.12 >/dev/null; then
            echo "Install Python 3.12 for Apple Silicon and rerun setup." >&2
            exit 1
        fi
        python3.12 -m venv .venv-mac
    fi
    "$python" - <<'PYTHON'
import platform
import sys
if platform.machine() != "arm64" or sys.version_info[:2] != (3, 12):
    sys.exit("Use an arm64 Python 3.12 interpreter.")
PYTHON
    "$python" -m pip install -r requirements-studio.txt
    exec "$python" studio_models.py
fi
if [[ ! -x "$python" ]]; then
    echo "Run bash mac-studio.sh setup first." >&2
    exit 1
fi
if [[ "$1" == benchmark ]]; then
    exec "$python" benchmark_device.py
fi
exec "$python" studio.py
