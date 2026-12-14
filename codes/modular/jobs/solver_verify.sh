#!/bin/bash
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Slurm allocation required}" "${REFERENCE:?Supply frozen reference directory}"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=${RESULT_ROOT:-.}
mode=${1:-study}
flags=()
if [[ $mode == refined ]]; then flags+=(--refined); else [[ $mode == study ]]; fi
mkdir -p "$root/checks"
"$HOME/CODES/.venv/bin/python" -m codes.modular.solver_metrics --study "$root/$mode" \
    --reference "$REFERENCE" --output "$root/checks/$mode.json" "${flags[@]}"
"$HOME/CODES/.venv/bin/python" - "$root/checks/$mode.json" <<'PY'
import json
import sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())
if result["missing"] or result["anomalies"]:
    raise SystemExit("Incomplete or invalid cohort")
PY
