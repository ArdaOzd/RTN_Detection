#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

sensor=${1:?Supply a sensor}
source=$(rtn_path DATA_ROOT "${2:?Supply a source directory}")
output=$(rtn_path RESULTS_ROOT "${3:?Supply an output directory}")
cpus=$(rtn_cluster allocation)
if (( cpus < 2 )); then
    echo "Tile preparation needs a CPU for the coordinator and at least one worker" >&2
    exit 2
fi
mkdir -p -- "$output"
rtn_time "$process_format" "$output/preparation.time" cpu codes.modular.prepare_paper_tile \
    --sensor "$sensor" --source-dir "$source" --out "$output" --workers "$((cpus - 1))" \
    > "$output/preparation.json" 2> "$output/preparation.errors"
