#!/bin/bash
set -euo pipefail

job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

sensor=${1:?Supply a sensor}
mode=${2:?Supply verify or science}
work=$(rtn_path RESULTS_ROOT .)
policy="$repo/codes/modular/refinement_policy_v2.json"
backends=(cpu gpu_codes gpu_codes_w0)

stage() {
    local output=$1
    shift
    rtn_stage "$output" cpu "$@"
}

prepared="$work/prepared/$sensor"
if [[ "$mode" == verify ]]; then
    fits_source=$(rtn_path DATA_ROOT "${3:?Supply the original FITS source directory}")
    for cohort in full heldout controls; do
        verify_options=(--sensor "$sensor" --expect-policy "$policy" --expect-refinement-scope all)
        case "$cohort" in
            full)
                base="$work/fits/r2/$sensor"
                data="$prepared"
                verify_options+=(--paper --full-round --fits-source "$fits_source")
                ;;
            heldout)
                base="$work/fits/holdout-r2/$sensor"
                data="$prepared"
                verify_options+=(--paper)
                ;;
            controls)
                base="$work/controls/r2/$sensor"
                data="$work/controls/r1/$sensor/prepared"
                ;;
        esac
        for backend in "${backends[@]}"; do
            verify_options+=(--run "$base/$backend" --telemetry "$base/$backend")
        done
        stage "$work/checks/r2/$sensor/verified/$cohort" codes.modular.verify_results \
            --prepared "$data" "${verify_options[@]}"
    done
elif [[ "$mode" == science ]]; then
    evidence=(--prepared "$prepared" --raw "$work/inputs/$sensor/raw.npy"
        --frames "$work/inputs/$sensor/frames.jsonl" --chronology-manifest "$work/inputs/$sensor/chronology.json")
    real_runs=()
    comparison_runs=()
    heldout_runs=()
    control_runs=()
    for backend in "${backends[@]}"; do
        real_runs+=(--run "$backend=$work/fits/r2/$sensor/$backend")
        comparison_runs+=(--run "${backend}_r1=$work/fits/r1/$sensor/$backend"
            --run "${backend}_r2=$work/fits/r2/$sensor/$backend")
        heldout_runs+=(--run "$backend=$work/fits/holdout-r2/$sensor/$backend")
        control_runs+=(--run "${backend}_r1=$work/controls/r1/$sensor/$backend"
            --run "${backend}_r2=$work/controls/r2/$sensor/$backend")
    done
    out="$work/checks/r2/$sensor/real"
    stage "$out" codes.modular.science audit-real "${evidence[@]}" "${real_runs[@]}" --out "$out/score.json"
    out="$work/checks/r2/$sensor/comparison"
    stage "$out" codes.modular.science audit-real "${evidence[@]}" "${comparison_runs[@]}" --out "$out/score.json"
    out="$work/checks/holdout-r2/$sensor"
    stage "$out" codes.modular.science audit-real "${evidence[@]}" "${heldout_runs[@]}" \
        --pixel-split heldout --out "$out/score.json"
    for backend in "${backends[@]}"; do
        out="$work/checks/r2-heldout/$sensor/$backend"
        stage "$out" codes.modular.evaluate_refinement --prepared "$prepared" \
            --baseline "$work/fits/holdout-r1/$sensor/$backend" --refined "$work/fits/holdout-r2/$sensor/$backend" \
            --policy "$policy" --out "$out/score.json"
    done
    out="$work/controls/r2/$sensor/score"
    stage "$out" codes.modular.science score-synthetic --controls "$work/controls/r1/$sensor/input" \
        --prepared "$work/controls/r1/$sensor/prepared" "${control_runs[@]}" --out "$out/score.json"
else
    printf 'Use verify or science as the R2 audit stage.\n' >&2
    exit 1
fi
