#!/bin/bash
set -euo pipefail

python=$1
code=$2
source=$3
output=$4
sensor=$5

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$output"
/usr/bin/time -f '{"wall_seconds":%e,"user_seconds":%U,"system_seconds":%S,"max_rss_kib":%M,"exit_code":%x}' \
    -o "$output/preparation.time" "$python" "$code" --sensor "$sensor" --source-dir "$source" \
    --out "$output" --workers "$((SLURM_CPUS_PER_TASK - 1))" > "$output/preparation.json" \
    2> >(sed -E 's#(/[^ "<>]+)+#<path>#g' > "$output/preparation.errors")
