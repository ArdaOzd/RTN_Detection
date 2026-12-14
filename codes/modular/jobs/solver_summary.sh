#!/bin/bash
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Slurm allocation required}" "${REFERENCE:?Supply frozen reference directory}"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$HOME/CODES/.venv/bin/python" -m codes.modular.solver_summary --root "${RESULT_ROOT:-.}" --reference "$REFERENCE"
