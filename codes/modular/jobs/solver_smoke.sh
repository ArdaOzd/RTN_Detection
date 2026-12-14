#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Slurm allocation required}"
work="$PWD"
cd ../paper-block-20261211
export PYTHONPATH="$work"
export PYTHONHOME="$PWD/runtime/py311"
export LD_LIBRARY_PATH="$PYTHONHOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$work:$HOME/CODES/.venv/lib/python3.11/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$work"
"$PYTHONHOME/bin/python3.11" -u -m codes.modular.jobs.solver_smoke "$@"
