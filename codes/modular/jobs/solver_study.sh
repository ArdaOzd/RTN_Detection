#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

round=${ROUND:-study}
case "$round" in
    study|refined) ;;
    *) echo "Choose ROUND=study or ROUND=refined" >&2; exit 2 ;;
esac
[[ $# -ge 1 ]] || { echo "Supply cpu or one or more GPU methods" >&2; exit 2; }
for solver in "$@"; do
    case "$solver" in
        cpu) [[ $# == 1 ]] || { echo "Run cpu in its own allocation" >&2; exit 2; } ;;
        adam|fused|trf|lm|varpro) ;;
        *) echo "Unsupported solver" >&2; exit 2 ;;
    esac
done
reference=$(rtn_reference)
results=$(rtn_path RESULTS_ROOT "${RESULTS:-$round}")
baseline=$(rtn_path RESULTS_ROOT "${BASELINE:-study}")
workers=$(rtn_cluster allocation)
device=cuda
[[ $1 != cpu ]] || device=cpu
trap rtn_stop_monitor EXIT

for method in "$@"; do
    for camera in c4 c5; do
        for cohort in full heldout controls; do
            output="$results/$camera/$method/$cohort"
            if [[ $round == refined ]]; then
                prepared="$reference/prepared/$camera"
                if [[ $cohort == controls ]]; then
                    prepared="$reference/controls/r1/$camera/prepared"
                fi
                command=(codes.modular.refine --prepared "$prepared" --policy codes/modular/refinement_policy_v2.json
                         --baseline "$baseline/$camera/$method/$cohort" --scope all --workers "$workers")
            else
                command=(codes.modular.solver_study --reference "$reference" --camera "$camera"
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
                rtn_exec "$device" "${command[@]}" --out "$output"
                grep -q '"exit_code":0' "$output/process-time.json"
                continue
            fi
            mkdir -p -- "$output"
            # The PBS identifier can contain a private server name.
            if [[ -n ${SLURM_JOB_ID:-} ]]; then
                printf '%s\n' "$SLURM_JOB_ID" > "$output/slurm-job-id"
            elif [[ -n ${PBS_JOBID:-} ]]; then
                printf '%s\n' "${PBS_JOBID%%.*}" > "$output/pbs-job-id"
            fi
            if [[ $device == cuda ]]; then
                rtn_start_monitor "$output/nvidia-smi.csv" --loop-ms=250 \
                    timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw
            fi
            echo "$camera $method $cohort"
            rtn_time "$process_format" "$output/process-time.json" "$device" "${command[@]}" --out "$output"
            rtn_stop_monitor
        done
    done
done
