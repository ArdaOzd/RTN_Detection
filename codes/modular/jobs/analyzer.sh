#!/bin/bash
# Called by codes.modular.main --submit from the project root on Phoebe.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Slurm allocation required}" "${SLURM_CPUS_PER_TASK:?CPU budget required}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
python="$HOME/CODES/.venv/bin/python"
if [[ $1 == cuda ]]; then
    export PYTHONHOME="$HOME/CODES/NEW_CODES/paper-block-20261211/runtime/py311"
    export LD_LIBRARY_PATH="$PYTHONHOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PYTHONPATH="$PWD:$HOME/CODES/.venv/lib/python3.11/site-packages"
    python="$PYTHONHOME/bin/python3.11"
fi
shift
exec "$python" -u -m codes.modular.main "$@"
