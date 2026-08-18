#!/usr/bin/env bash
# Launch the Python-main application on the target board.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/board_env.sh"
cd "$SCRIPT_DIR"
export STROKE_REHAB_ROOT="${STROKE_REHAB_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
RECORD_DIR="${STROKE_REHAB_RECORD_DIR:-$SCRIPT_DIR/recordings}"
mkdir -p "$RECORD_DIR"
PYTHON_BIN="${STROKE_REHAB_PYTHON:-$SCRIPT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python interpreter not found: $PYTHON_BIN" >&2
    exit 1
fi
command -v taskset >/dev/null 2>&1 || { echo "taskset is required for CPU2-3 binding" >&2; exit 1; }
export OMP_NUM_THREADS=2
export OMP_THREAD_LIMIT=2
export OMP_PROC_BIND=true
export OMP_PLACES=cores
export STROKE_DETECTOR_BACKEND=ncnn
export STROKE_INFERENCE_CPUS=2,3
exec taskset -c 2,3 "$PYTHON_BIN" main.py "$@"
