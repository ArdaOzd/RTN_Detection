#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

reference=$(rtn_reference)
mode=${1:-study}
root=$(rtn_path RESULTS_ROOT "${2:-${RESULT_ROOT:-.}}")
flags=()
case "$mode" in
    study) ;;
    refined) flags+=(--refined) ;;
    *) echo "Choose study or refined" >&2; exit 2 ;;
esac
rtn_exec cpu codes.modular.solver_metrics --study "$root/$mode" \
    --reference "$reference" --output "$root/checks/$mode.json" "${flags[@]}"
python3 - "$root/checks/$mode.json" <<'PY'
import json
import sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())
if result["missing"] or result["anomalies"]:
    raise SystemExit("Incomplete or invalid cohort")
PY
