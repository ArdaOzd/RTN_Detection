#!/bin/bash
# Called by codes.modular.main --submit in its scheduler allocation.
set -euo pipefail
umask 077
root=$1
config=$2
export RTN_EXPERIMENT_ID=$3 RTN_JOB_ID=$4
device=$5
shift 5
cd "$root" 2>/dev/null || { echo "Project directory is unavailable" >&2; exit 1; }
exec python3 -m codes.modular.cluster --config "$config" exec --allocated "$device" codes.modular.main "$@"
