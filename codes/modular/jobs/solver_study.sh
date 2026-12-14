#!/bin/bash
# Submit from the study workspace, adjacent to the frozen paper-block directory.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Slurm allocation required}" "${SLURM_CPUS_PER_TASK:?CPU budget required}"
reference=${REFERENCE:-../paper-block-20261211}
reference=$(cd "$reference" && pwd)
round=${ROUND:-study}
case "$round" in
    study|refined) ;;
    *) echo "Choose ROUND=study or ROUND=refined" >&2; exit 2 ;;
esac
results=${RESULTS:-$round}
[[ $# -ge 1 ]] || { echo "Supply cpu or one or more GPU methods" >&2; exit 2; }
for solver in "$@"; do
    case "$solver" in
        cpu) [[ $# == 1 ]] || exit 2 ;;
        adam|fused|trf|lm|varpro) ;;
        *) echo "Unsupported solver" >&2; exit 2 ;;
    esac
done
python="$HOME/CODES/.venv/bin/python"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $1 != cpu ]]; then
    export PYTHONHOME="$reference/runtime/py311"
    export LD_LIBRARY_PATH="$PYTHONHOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PYTHONPATH="$PWD:$HOME/CODES/.venv/lib/python3.11/site-packages"
    python="$PYTHONHOME/bin/python3.11"
    mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
    selector=()
    if [[ ${#gpus[@]} != 1 ]]; then
        [[ ${SLURM_JOB_GPUS:-} =~ ^[0-9]+$ ]] || exit 2
        selector=(--id "$SLURM_JOB_GPUS")
    fi
fi
monitor=
stop_monitor() {
    if [[ -n $monitor ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        monitor=
    fi
}
trap stop_monitor EXIT
for method in "$@"; do
    for camera in c4 c5; do
        for cohort in full heldout controls; do
            output="$results/$camera/$method/$cohort"
            if [[ $round == refined ]]; then
                prepared="$reference/prepared/$camera"
                if [[ $cohort == controls ]]; then
                    prepared="$reference/controls/r1/$camera/prepared"
                fi
                command=(-m codes.modular.refine --prepared "$prepared" --policy codes/modular/refinement_policy_v2.json
                         --baseline "${BASELINE:-study}/$camera/$method/$cohort" --scope all
                         --workers "$SLURM_CPUS_PER_TASK")
            else
                command=(-m codes.modular.solver_study --reference "$reference" --camera "$camera"
                         --method "$method" --cohort "$cohort")
            fi
            if [[ -n ${BATCH_SIZE:-} ]]; then
                command+=(--batch-size "$BATCH_SIZE")
            elif [[ $round == refined && $method == cpu && $cohort == full ]]; then
                # The full-block scan benefits from fewer checkpoints. Keep the
                # original granularity on smaller held-out and control cohorts.
                command+=(--batch-size 256)
            fi
            if [[ -s "$output/metadata.json" ]]; then
                # Check source identity and digests before keeping original telemetry.
                "$python" "${command[@]}" --out "$output"
                grep -q '"exit_code":0' "$output/process-time.json"
                continue
            fi
            mkdir -p "$output"
            printf '%s\n' "$SLURM_JOB_ID" > "$output/slurm-job-id"
            if [[ $method != cpu ]]; then
                nvidia-smi "${selector[@]}" --loop-ms=250 \
                    --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
                    --format=csv,nounits > "$output/nvidia-smi.csv" 2>/dev/null &
                monitor=$!
            fi
            echo "$camera $method $cohort"
            /usr/bin/time -q -f '{"wall_seconds":%e,"user_seconds":%U,"system_seconds":%S,"max_rss_kib":%M,"exit_code":%x}' \
                -o "$output/process-time.json" "$python" -u "${command[@]}" --out "$output"
            stop_monitor
        done
    done
done
