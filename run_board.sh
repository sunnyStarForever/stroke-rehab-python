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
command -v taskset >/dev/null 2>&1 || { echo "taskset is required for the board CPU policy" >&2; exit 1; }
export OMP_NUM_THREADS=2
export OMP_THREAD_LIMIT=2
# The NCNN bridges pin their two OpenMP team members explicitly to CPU2/CPU3.
# Disable libgomp's process-global placement policy so it cannot override the
# explicit CPU2/CPU3 placement performed by the NCNN bridges.
export OMP_PROC_BIND=false
unset OMP_PLACES GOMP_CPU_AFFINITY
export STROKE_DETECTOR_BACKEND=ncnn
export STROKE_POSE_BACKEND="${STROKE_POSE_BACKEND:-ncnn}"
export STROKE_INFERENCE_CPUS=2,3
# Throughput-first policy (scheme B): the general process may use every Linux
# application core.  Capture threads are pinned to CPU0 by the native camera
# configuration, the depth/3D worker is pinned to CPU2, and NCNN uses CPU2-3.
# CPU1 is reserved for the small-core EMG path and must not be included here.
exec taskset -c 0,2,3 "$PYTHON_BIN" main.py "$@"
