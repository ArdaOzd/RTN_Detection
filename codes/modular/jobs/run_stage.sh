#!/bin/bash
set -euo pipefail

python=$1
output=$2
device=$3
shift 3

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$output"
if [[ "$device" == cuda ]]; then
    if [[ -x "$PWD/runtime/py311/bin/python3.11" ]]; then
        export PYTHONHOME="$PWD/runtime/py311"
        export LD_LIBRARY_PATH="$PYTHONHOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export PYTHONPATH="$PYTHONPATH:${python%/bin/python}/lib/python3.11/site-packages"
        python="$PYTHONHOME/bin/python3.11"
    fi
    mapfile -t gpu_indices < <(nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null)
    selector=()
    if [[ "${#gpu_indices[@]}" != 1 && "${SLURM_JOB_GPUS:-}" =~ ^[0-9]+$ ]]; then
        selector=(--id "$SLURM_JOB_GPUS")
    fi
    if [[ "${#gpu_indices[@]}" == 1 || "${#selector[@]}" != 0 ]]; then
        nvidia-smi "${selector[@]}" --loop=2 \
            --query-gpu=timestamp,name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
            --format=csv,nounits > "$output/nvidia-smi.csv" 2> /dev/null &
        monitor=$!
        trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
    fi
fi

/usr/bin/time -q -f '{"wall_seconds":%e,"user_seconds":%U,"system_seconds":%S,"max_rss_kib":%M,"exit_code":%x}' \
    -o "$output/process-time.json" "$python" "$@" > "$output/stdout.log" \
    2> >(sed -E 's#(/[^ "<>]+)+#<path>#g' > "$output/stderr.log")
