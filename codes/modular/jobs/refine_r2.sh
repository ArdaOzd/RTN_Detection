#!/bin/bash
set -euo pipefail

python=$1
work=$2
sensor=$3
backend=$4
workers=$5
policy=$6
expected_policy_sha256=$7
runner="$work/codes/modular/jobs/run_stage.sh"

read -r actual_policy_sha256 _ < <(sha256sum -- "$policy")
if [[ "$actual_policy_sha256" != "$expected_policy_sha256" ]]; then
    printf 'Refinement policy does not match the frozen SHA-256.\n' >&2
    exit 1
fi
cd "$work/refinement-v2"

if [[ "$backend" == cpu ]]; then
    device=cpu
else
    device=cuda
fi

for cohort in full heldout controls; do
    case "$cohort" in
        full)
            baseline="$work/fits/r1/$sensor/$backend"
            prepared="$work/prepared/$sensor"
            output="$work/fits/r2/$sensor/$backend"
            scope=all
            ;;
        heldout)
            baseline="$work/fits/holdout-r1/$sensor/$backend"
            prepared="$work/prepared/$sensor"
            output="$work/fits/holdout-r2/$sensor/$backend"
            scope=all
            ;;
        controls)
            baseline="$work/controls/r1/$sensor/$backend"
            prepared="$work/controls/r1/$sensor/prepared"
            output="$work/controls/r2/$sensor/$backend"
            scope=all
            ;;
    esac
    if [[ -s "$output/fits.npz" && -s "$output/trials.npz" ]] &&
        grep -Fq "\"refinement_policy_sha256\": \"$expected_policy_sha256\"" "$output/metadata.json" 2>/dev/null &&
        grep -Fq '"exit_code":0' "$output/process-time.json" 2>/dev/null; then
        continue
    fi
    bash "$runner" "$python" "$output" "$device" -m codes.modular.refine \
        --prepared "$prepared" --baseline "$baseline" --policy "$policy" --out "$output" \
        --scope "$scope" --workers "$workers"
done
