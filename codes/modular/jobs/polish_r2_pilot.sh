#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

device=${1:?Supply cpu or cuda}
shift
work=$(rtn_path RESULTS_ROOT .)
case "$device" in
    cpu) backends=(cpu) ;;
    cuda) backends=(gpu_codes gpu_codes_w0) ;;
    *) echo "Choose cpu or cuda" >&2; exit 2 ;;
esac

for sensor in "$@"; do
    for backend in "${backends[@]}"; do
        out="$work/checks/r2-pilot/$sensor/$backend"
        rtn_stage "$out" "$device" codes.modular.polish_dev \
            --prepared "$work/prepared/$sensor" --baseline "$work/fits/r1/$sensor/$backend" \
            --out "$out" --max-rows 256
    done
done
