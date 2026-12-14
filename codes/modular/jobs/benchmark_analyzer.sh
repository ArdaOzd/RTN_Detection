#!/bin/bash
set -euo pipefail
job_dir=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$job_dir/_job.sh" ]] || job_dir="${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}/codes/modular/jobs"
source "$job_dir/_job.sh"

method=${1:?Supply cpu or trf}
shift
case "$method" in
    cpu) device=cpu ;;
    trf) device=cuda ;;
    *) echo "Choose cpu or trf" >&2; exit 2 ;;
esac
[[ $# -ge 1 ]] || { echo "Supply one or more benchmark arms" >&2; exit 2; }
for arm in "$@"; do
    [[ $arm =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || { echo "Use a simple name for each benchmark arm" >&2; exit 2; }
done
reference=$(rtn_reference)
measurements=$(rtn_path RESULTS_ROOT measurements)
rtn_cluster allocation >/dev/null
for arm in "$@"; do
    kind=direct
    [[ $arm != new* ]] || kind=composed
    for camera in c4 c5; do
        source=$reference/inputs/$camera
        [[ $method != trf ]] || source=$reference/prepared/$camera
        out=$measurements/$arm/$method/$camera
        mkdir -p -- "$(dirname -- "$out")"
        echo "$camera $arm $method"
        rtn_time '%e %U %S %M %x' "$out.time" "$device" codes.modular.jobs.benchmark_analyzer \
            "$source" "$out" "$camera" "$method" "$kind"
    done
done
