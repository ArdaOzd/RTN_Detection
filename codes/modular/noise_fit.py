"""Fit quantized paired noise mixtures to training counts only."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np

from .noise_scores import cdf, pdf

ORDERS = (1, 3, 5, 7)
STEP = 1 / 256


@lru_cache(maxsize=8)
def _table(kernel):
    z = np.arange(0, 160 + STEP, STEP)
    return cdf(-z, kernel), pdf(z, kernel)


def build_solver(directory):
    """Compile a private, per-run CPU library. No OpenMP or native BLAS workers."""
    source = Path(__file__).with_suffix(".cpp")
    output = Path(directory).resolve() / "noise_fit.so"
    if output.exists():
        raise FileExistsError("Choose a fresh build directory")
    subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", source, "-o", output],
                   check=True, capture_output=True)
    module = ct.CDLL(str(output))
    solve = module.noise_fit
    array = np.ctypeslib.ndpointer
    doubles = array(dtype=np.float64, flags="C_CONTIGUOUS")
    solve.argtypes = [ct.c_int, ct.c_int, doubles, array(dtype=np.int64, flags="C_CONTIGUOUS"),
                      doubles, ct.c_double, doubles, doubles, ct.c_int, ct.c_double, doubles,
                      doubles, array(dtype=np.int32, flags="C_CONTIGUOUS")]
    solve.restype = None
    solve.prune = module.noise_prune
    solve.prune.restype = None
    solve.prune.argtypes = [ct.c_int, *solve.argtypes[2:10], doubles, doubles, doubles,
                            *([solve.argtypes[-1]] * 3)]
    return solve


def fit(solve, data, camera, kernel, order, workers, previous=None):
    """Each larger fit embeds its predecessor and tries additional starting geometries."""
    if order not in ORDERS or camera not in ("c4", "c5") or not 1 <= workers <= 6:
        raise ValueError("Invalid camera, component count or worker count")
    width = 2 + 3 * (order // 2)
    left = np.ascontiguousarray(data["left"], dtype=np.float64)
    offsets = np.ascontiguousarray(data["offsets"], dtype=np.int64)
    train = np.ascontiguousarray(data["train"], dtype=np.float64)
    n = len(left)
    if (left.shape != (n,) or not n or not np.isfinite(left).all() or offsets.shape != (n+1,)
            or offsets[0] != 0 or train.shape != (offsets[-1],) or np.any(np.diff(offsets) <= 0)
            or np.any(np.diff(offsets) > 65536) or not np.isfinite(train).all()
            or np.any(train < 0) or np.any(np.add.reduceat(train, offsets[:-1]) <= 0)):
        raise ValueError("Invalid training histograms")
    if order == 1:
        previous = np.empty((n, 0))
    else:
        previous = np.ascontiguousarray(previous, dtype=np.float64)
        if (previous.shape != (n, width - 3) or not np.isfinite(previous).all()
                or np.any(previous[:, 1] <= 0)):
            raise ValueError("Provide the preceding order on the same pixels")
    params = np.empty((n, width), dtype=np.float64)
    status = np.empty(n, dtype=np.int32)
    q, density = _table(kernel)

    def chunk(start):
        end = min(start + 128, n)
        solve(end-start, width, left[start:end], offsets[start:end+1], train,
              50 if camera == "c4" else 100, q, density, len(q)-1, STEP,
              previous[start:end], params[start:end], status[start:end])

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(chunk, range(0, n, 128)))
    if not np.isfinite(params).all():
        raise ArithmeticError("Nonfinite mixture fit")
    return params, status


def subset(data, selected):
    """Subset packed rows without truncating empty bins inside their support."""
    lengths = np.diff(data["offsets"])
    keep = np.repeat(selected, lengths)
    return dict(left=data["left"][selected], train=data["train"][keep], test=data["test"][keep],
                offsets=np.r_[0, np.cumsum(lengths[selected], dtype=np.int64)])

def mixture_path(solve, data, camera, kernel, workers, single):
    """Fit 3/5/7, then test whether the winning higher orders need their extra pair."""
    fits = {}
    previous = single
    for order in ORDERS[1:]:
        fits[order] = fit(solve, data, camera, kernel, order, workers, previous)
        previous = fits[order][0]
    left = np.ascontiguousarray(data["left"], dtype=np.float64)
    offsets = np.ascontiguousarray(data["offsets"], dtype=np.int64)
    train = np.ascontiguousarray(data["train"], dtype=np.float64)
    q, density = _table(kernel)

    def chunk(start):
        end = min(start + 128, len(left))
        arrays = [pair[field][start:end] for field in (0, 1) for pair in fits.values()]
        solve.prune(end-start, left[start:end], offsets[start:end+1], train,
                    50 if camera == "c4" else 100, q, density, len(q)-1, STEP, *arrays)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(chunk, range(0, len(left), 128)))
    return fits
