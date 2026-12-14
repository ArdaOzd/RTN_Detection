#!/bin/bash
set -euo pipefail

python=$1
device=$2
runner=codes/modular/jobs/run_stage.sh

if [[ "$device" == cuda ]]; then
    backends=(gpu_codes gpu_codes_w0)
elif [[ "$device" == cpu ]]; then
    backends=(cpu)
else
    printf 'Use cpu or cuda for the seed development pilot.\n' >&2
    exit 1
fi

for backend in "${backends[@]}"; do
    real="checks/r2-seed/real/c5/$backend"
    controls="checks/r2-seed/controls/c5/$backend"
    bash "$runner" "$python" "$real" "$device" -m codes.modular.seed_dev \
        --prepared prepared/c5 --baseline "fits/r1/c5/$backend" --out "$real" --max-rows 256 --batch-size 128
    bash "$runner" "$python" "$controls" "$device" -m codes.modular.seed_dev \
        --prepared controls/r1/c5/prepared --baseline "controls/r1/c5/$backend" --out "$controls" \
        --max-rows 256 --batch-size 128
done
