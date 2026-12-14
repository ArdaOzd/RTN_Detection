#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

device=${1:?Supply cpu or cuda}
work=$(rtn_path RESULTS_ROOT .)
case "$device" in
    cpu) backends=(cpu) ;;
    cuda) backends=(gpu_codes gpu_codes_w0) ;;
    *) echo "Choose cpu or cuda" >&2; exit 2 ;;
esac

for backend in "${backends[@]}"; do
    real="$work/checks/r2-seed/real/c5/$backend"
    controls="$work/checks/r2-seed/controls/c5/$backend"
    rtn_stage "$real" "$device" codes.modular.seed_dev \
        --prepared "$work/prepared/c5" --baseline "$work/fits/r1/c5/$backend" \
        --out "$real" --max-rows 256 --batch-size 128
    rtn_stage "$controls" "$device" codes.modular.seed_dev \
        --prepared "$work/controls/r1/c5/prepared" --baseline "$work/controls/r1/c5/$backend" --out "$controls" \
        --max-rows 256 --batch-size 128
done
