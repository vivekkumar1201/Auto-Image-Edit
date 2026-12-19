#!/bin/bash
set -eu
cd "$(dirname "$0")"
usage() {
    echo "Usage: bash mac-studio.sh {setup|run|benchmark|setup-v2|benchmark-v2|export-coreml}" >&2
    exit 2
}
[[ $# == 1 ]] || usage
case "$1" in setup|run|benchmark|setup-v2|benchmark-v2|export-coreml) ;; *) usage ;; esac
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
if [[ "$1" == setup-v2 ]]; then
    # V2 adds GeoCalib and Core ML tools, then fetches GeoCalib's pinhole weights once so later runs stay offline.
    "$python" -m pip install -r requirements-v2-mac.txt
    "$python" studio_models.py
    exec "$python" -c "from geocalib import GeoCalib; GeoCalib(weights='pinhole'); print('GeoCalib weights cached')"
fi
if [[ "$1" == benchmark-v2 ]]; then
    PYTHONPATH=. "$python" -m ondevice.benchmark --out results-device --lama \
        --depth-int8 "$HOME/.cache/relocation-studio/outdoor-int8.onnx"
    exec env PYTHONPATH=. "$python" -m ondevice.export_coreml --out models-coreml --validate
fi
if [[ "$1" == export-coreml ]]; then
    exec env PYTHONPATH=. "$python" -m ondevice.export_coreml --out models-coreml --validate
fi
if [[ "$1" == benchmark ]]; then
    exec "$python" benchmark_device.py
fi
exec "$python" studio.py
