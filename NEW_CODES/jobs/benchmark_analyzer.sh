#!/bin/bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=$HOME/CODES/.venv/bin/python
reference=$PWD/../paper-block-20261211
method=$1
shift
if [[ $method == trf ]]; then
    export PYTHONHOME=$reference/runtime/py311
    export LD_LIBRARY_PATH=$PYTHONHOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    python=$PYTHONHOME/bin/python3.11
fi
for arm in "$@"; do
    code=baseline
    kind=direct
    if [[ $arm == new* ]]; then code=${VERSION:-release}; kind=composed; fi
    export PYTHONPATH=$PWD/$code
    if [[ $method == trf ]]; then
        export PYTHONPATH=$PYTHONPATH:$HOME/CODES/.venv/lib/python3.11/site-packages
    fi
    for camera in c4 c5; do
        source=$reference/inputs/$camera
        if [[ $method == trf ]]; then source=$reference/prepared/$camera; fi
        out=$PWD/measurements/$arm/$method/$camera
        mkdir -p "$(dirname "$out")"
        echo "$camera $arm $method"
        /usr/bin/time -q -f '%e %U %S %M %x' -o "$out.time" "$python" -u benchmark_analyzer.py "$source" "$out" "$camera" "$method" "$kind"
    done
done
