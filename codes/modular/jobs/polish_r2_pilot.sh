#!/bin/bash
set -euo pipefail

python=$1
device=$2
shift 2
runner=codes/modular/jobs/run_stage.sh

if [[ "$device" == cuda ]]; then
    backends=(gpu_codes gpu_codes_w0)
elif [[ "$device" == cpu ]]; then
    backends=(cpu)
else
    printf 'Use cpu or cuda for the development pilot.\n' >&2
    exit 1
fi

for sensor in "$@"; do
    for backend in "${backends[@]}"; do
        out="checks/r2-pilot/$sensor/$backend"
        bash "$runner" "$python" "$out" "$device" -m codes.modular.polish_dev \
            --prepared "prepared/$sensor" --baseline "fits/r1/$sensor/$backend" --out "$out" --max-rows 256
    done
done
