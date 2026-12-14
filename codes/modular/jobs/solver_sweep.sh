#!/bin/bash
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Slurm allocation required}" "${REFERENCE:?Supply frozen reference directory}"
export PYTHONHOME="$(cd "$REFERENCE/runtime/py311" && pwd)"
export LD_LIBRARY_PATH="$PYTHONHOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD:$PWD/tests:$HOME/CODES/.venv/lib/python3.11/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python="$PYTHONHOME/bin/python3.11"
"$python" -m unittest test_gpu_trf.TrustRegionTests.test_cuda_matches_scipy \
    test_gpu_fused_adam.FusedAdamTests.test_cuda_matches_torch
"$python" -u -m codes.modular.solver_sweep --reference "$REFERENCE" --out sweep.json
