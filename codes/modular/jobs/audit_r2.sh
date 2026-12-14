#!/bin/bash
set -euo pipefail

python=$1
work=$2
sensor=$3
mode=$4
fits_source=$5
runner="$work/codes/modular/jobs/run_stage.sh"
policy="$work/codes/modular/refinement_policy_v2.json"
backends=(cpu gpu_codes gpu_codes_w0)

cd "$work/diagnostics/round2"

stage() {
    local output=$1
    shift
    bash "$runner" "$python" "$output" cpu "$@"
}

prepared="$work/prepared/$sensor"
if [[ "$mode" == verify ]]; then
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
        stage "$work/checks/r2/$sensor/verified/$cohort" -m codes.modular.verify_results \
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
    stage "$out" -m codes.modular.science audit-real "${evidence[@]}" "${real_runs[@]}" --out "$out/score.json"
    out="$work/checks/r2/$sensor/comparison"
    stage "$out" -m codes.modular.science audit-real "${evidence[@]}" "${comparison_runs[@]}" --out "$out/score.json"
    out="$work/checks/holdout-r2/$sensor"
    stage "$out" -m codes.modular.science audit-real "${evidence[@]}" "${heldout_runs[@]}" \
        --pixel-split heldout --out "$out/score.json"
    for backend in "${backends[@]}"; do
        out="$work/checks/r2-heldout/$sensor/$backend"
        stage "$out" -m codes.modular.evaluate_refinement --prepared "$prepared" \
            --baseline "$work/fits/holdout-r1/$sensor/$backend" --refined "$work/fits/holdout-r2/$sensor/$backend" \
            --policy "$policy" --out "$out/score.json"
    done
    out="$work/controls/r2/$sensor/score"
    stage "$out" -m codes.modular.science score-synthetic --controls "$work/controls/r1/$sensor/input" \
        --prepared "$work/controls/r1/$sensor/prepared" "${control_runs[@]}" --out "$out/score.json"
else
    printf 'Use verify or science as the R2 audit stage.\n' >&2
    exit 1
fi
