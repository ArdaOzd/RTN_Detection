#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

reference=$(rtn_reference)
output=$(rtn_path RESULTS_ROOT "${1:-sweep.json}")
rtn_exec cuda unittest discover -s tests -p test_gpu_trf.py -k test_cuda_matches_scipy
rtn_exec cuda unittest discover -s tests -p test_gpu_fused_adam.py -k test_cuda_matches_torch
mkdir -p -- "$(dirname -- "$output")"
rtn_exec cuda codes.modular.solver_sweep --reference "$reference" --out "$output"
