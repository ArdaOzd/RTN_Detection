#!/bin/bash
set -euo pipefail

python=$1
mode=$2
root=controls/r1
runner=codes/modular/jobs/run_stage.sh

for sensor in c4 c5; do
    directory="$root/$sensor"
    input="$directory/input"
    prepared="$directory/prepared"
    if [[ "$mode" == cpu ]]; then
        if [[ ! -s "$input/truth.npz" ]]; then
            bash "$runner" "$python" "$input" cpu -m codes.modular.science generate --sensor "$sensor" --out "$input"
        fi
        if [[ ! -s "$prepared/metadata.json" ]]; then
            bash "$runner" "$python" "$prepared" cpu -m codes.modular.compare prepare --sensor "$sensor" \
                --raw "$input/raw.npy" --allow-nonpaper --force-all --out "$prepared"
        fi
        out="$directory/cpu"
        bash "$runner" "$python" "$out" cpu -m codes.modular.compare fit --prepared "$prepared" --backend cpu \
            --components 5 --workers 2 --fit-split all --out "$out"
    elif [[ "$mode" == cuda ]]; then
        for backend in gpu_codes gpu_codes_w0; do
            out="$directory/$backend"
            bash "$runner" "$python" "$out" cuda -m codes.modular.compare fit --prepared "$prepared" \
                --backend "$backend" --components 5 --fit-split all --max-steps 1200 --batch-size 256 --out "$out"
        done
    elif [[ "$mode" == score ]]; then
        results="$directory/score"
        bash "$runner" "$python" "$results" cpu -m codes.modular.science score-synthetic --controls "$input" \
            --prepared "$prepared" --run "cpu=$directory/cpu" --run "gpu_codes=$directory/gpu_codes" \
            --run "gpu_codes_w0=$directory/gpu_codes_w0" --out "$results/score.json"
    else
        printf 'Use cpu, cuda or score as the control stage.\n' >&2
        exit 1
    fi
done
