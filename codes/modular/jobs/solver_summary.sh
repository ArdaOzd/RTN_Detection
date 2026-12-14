#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

reference=$(rtn_reference)
root=$(rtn_path RESULTS_ROOT "${1:-${RESULT_ROOT:-.}}")
rtn_exec cpu codes.modular.solver_summary --root "$root" --reference "$reference"
