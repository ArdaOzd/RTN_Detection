#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

sensor=${1:?Supply a sensor}
backend=${2:?Supply a backend}
expected_policy_sha256=${3:?Supply the frozen policy SHA-256}
policy=${5:-codes/modular/refinement_policy_v2.json}
work=$(rtn_path RESULTS_ROOT .)
cpus=$(rtn_cluster allocation)
workers=${4:-}
case "$backend" in
    cpu) device=cpu; workers=${workers:-$cpus} ;;
    gpu_codes|gpu_codes_w0) device=cuda; workers=${workers:-1} ;;
    *) echo "Choose cpu, gpu_codes or gpu_codes_w0" >&2; exit 2 ;;
esac
if [[ ! $workers =~ ^[1-9][0-9]*$ ]] || (( workers > cpus )) || [[ $device == cuda && $workers != 1 ]]; then
    echo "Choose workers within the CPU grant. The GPU backends use one coordinator." >&2
    exit 2
fi

policy_checksum=$(rtn_sanitized sha256sum -- "$policy")
if [[ "${policy_checksum%% *}" != "$expected_policy_sha256" ]]; then
    printf 'Refinement policy does not match the frozen SHA-256.\n' >&2
    exit 1
fi

for cohort in full heldout controls; do
    case "$cohort" in
        full)
            baseline="$work/fits/r1/$sensor/$backend"
            prepared="$work/prepared/$sensor"
            output="$work/fits/r2/$sensor/$backend"
            ;;
        heldout)
            baseline="$work/fits/holdout-r1/$sensor/$backend"
            prepared="$work/prepared/$sensor"
            output="$work/fits/holdout-r2/$sensor/$backend"
            ;;
        controls)
            baseline="$work/controls/r1/$sensor/$backend"
            prepared="$work/controls/r1/$sensor/prepared"
            output="$work/controls/r2/$sensor/$backend"
            ;;
    esac
    if [[ -s "$output/fits.npz" && -s "$output/trials.npz" ]] &&
        grep -Fq "\"refinement_policy_sha256\": \"$expected_policy_sha256\"" "$output/metadata.json" 2>/dev/null &&
        grep -Fq '"exit_code":0' "$output/process-time.json" 2>/dev/null; then
        continue
    fi
    rtn_stage "$output" "$device" codes.modular.refine \
        --prepared "$prepared" --baseline "$baseline" --policy "$policy" --out "$output" \
        --scope all --workers "$workers"
done
