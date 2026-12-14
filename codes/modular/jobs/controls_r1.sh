#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

mode=${1:?Supply cpu, cuda or score}
case "$mode" in
    cpu|cuda|score) ;;
    *) echo "Choose cpu, cuda or score" >&2; exit 2 ;;
esac
root=$(rtn_path RESULTS_ROOT controls/r1)
cpus=$(rtn_cluster allocation)
workers=$(( cpus < 2 ? cpus : 2 ))

for sensor in c4 c5; do
    directory="$root/$sensor"
    input="$directory/input"
    prepared="$directory/prepared"
    if [[ "$mode" == cpu ]]; then
        if [[ ! -s "$input/truth.npz" ]]; then
            rtn_stage "$input" cpu codes.modular.science generate --sensor "$sensor" --out "$input"
        fi
        if [[ ! -s "$prepared/metadata.json" ]]; then
            rtn_stage "$prepared" cpu codes.modular.compare prepare --sensor "$sensor" \
                --raw "$input/raw.npy" --allow-nonpaper --force-all --out "$prepared"
        fi
        out="$directory/cpu"
        rtn_stage "$out" cpu codes.modular.compare fit --prepared "$prepared" --backend cpu \
            --components 5 --workers "$workers" --fit-split all --out "$out"
    elif [[ "$mode" == cuda ]]; then
        for backend in gpu_codes gpu_codes_w0; do
            out="$directory/$backend"
            rtn_stage "$out" cuda codes.modular.compare fit --prepared "$prepared" \
                --backend "$backend" --components 5 --fit-split all --max-steps 1200 --batch-size 256 --out "$out"
        done
    else
        results="$directory/score"
        rtn_stage "$results" cpu codes.modular.science score-synthetic --controls "$input" \
            --prepared "$prepared" --run "cpu=$directory/cpu" --run "gpu_codes=$directory/gpu_codes" \
            --run "gpu_codes_w0=$directory/gpu_codes_w0" --out "$results/score.json"
    fi
done
