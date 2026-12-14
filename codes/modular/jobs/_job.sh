# Shared setup for the ancillary shell entry points.
umask 077
if [[ -n ${RTN_CONFIG:-} && $RTN_CONFIG != /* ]]; then
    export RTN_CONFIG="$PWD/$RTN_CONFIG"
fi
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd -- "$repo"

rtn_cluster() { python3 -m codes.modular.cluster "$@"; }
rtn_exec() { rtn_sanitized rtn_cluster exec --allocated "$@"; }

rtn_reference() {
    local reference
    reference=$(rtn_cluster get REFERENCE) || return
    if [[ -z $reference ]]; then
        echo "Set REFERENCE in the configuration" >&2
        return 2
    fi
    printf '%s\n' "$reference"
}

rtn_path() {
    local key=$1 value=$2 base
    if [[ $value == /* ]]; then
        printf '%s\n' "$value"
    else
        base=$(rtn_cluster get "$key") || return
        printf '%s/%s\n' "${base:-$repo}" "$value"
    fi
}

rtn_redact() { sed -E 's#(/[^ "<>]+)+#<path>#g'; }

rtn_sanitized() {
    # Keep stdout on its original destination and filter stderr through the pipe.
    { "$@" 2>&1 1>&3 3>&- | rtn_redact >&2; } 3>&1
}

rtn_time() {
    local format=$1 output=$2 timer=time
    shift 2
    if command -v gtime >/dev/null 2>&1; then
        timer=gtime
    fi
    rtn_sanitized command "$timer" -q -f "$format" -o "$output" \
        python3 -m codes.modular.cluster exec --allocated "$@"
}

process_format='{"wall_seconds":%e,"user_seconds":%U,"system_seconds":%S,"max_rss_kib":%M,"exit_code":%x}'
monitor=

rtn_start_monitor() {
    local output=$1 interval=$2 fields=$3 observed
    local id=${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-}}
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    if [[ ! $id =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]]; then
        id=${CUDA_VISIBLE_DEVICES:-}
        if [[ ! $id =~ ^GPU-[[:xdigit:]-]+$ ]]; then
            observed=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null) || return 0
            # A CUDA ordinal can be remapped. Use it only when one physical device is visible.
            [[ $observed =~ ^[0-9]+$ ]] || return 0
            id=$observed
        fi
    fi
    nvidia-smi --id "$id" "$interval" --query-gpu="$fields" --format=csv,nounits > "$output" 2>/dev/null &
    monitor=$!
}

rtn_stop_monitor() {
    if [[ -n $monitor ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        monitor=
    fi
}

rtn_stage() (
    output=$1
    device=$2
    shift 2
    rtn_cluster allocation >/dev/null
    mkdir -p -- "$output"
    if [[ $device == cuda ]]; then
        trap rtn_stop_monitor EXIT
        rtn_start_monitor "$output/nvidia-smi.csv" --loop=2 \
            timestamp,name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw
    fi
    rtn_time "$process_format" "$output/process-time.json" "$device" "$@" \
        > "$output/stdout.log" 2> "$output/stderr.log"
)
