#!/usr/bin/env bash
set -euo pipefail
# Run from the project root with the studio environment activated and data/cache ready.
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
s=paper/journal/study
r=paper/journal/results
mkdir -p "$3" "$r"
python "$s/depth_run.py" "$1" "$3" "$r"
python "$s/compare.py" "$1" "$2" "$3" "$r"
python "$s/intent.py" "$r"
python "$s/timing.py" "$1" "$2" "$r"
python "$s/sensitivity.py" "$r"
python "$s/shift.py" "$r"
