"""Small fused Adam checks against the independent Torch/autograd solver."""

import ctypes
from dataclasses import replace
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from codes.modular import gpu_adaptive, gpu_fused_adam
from codes.modular.common_fit import build_case, predict


# One lane runs every parameter and bin for local checks. The CUDA test also
# exercises warp-wide reductions and the launch/stream interface.
_HOST = """
#include <cmath>
using namespace std;
#define __device__
#define __global__
#define __shared__
#define __syncwarp()
#define __shfl_xor_sync(mask, v, delta) 0.
#define LANES 1
struct Id { int x; };
Id blockIdx, threadIdx;
"""
_WRAPPER = """
extern "C" void run(double *x, double *y, double *w, double *starts,
                    double *lo, double *hi, double *out, int bins, int nstarts,
                    int budget, int patience, double tolerance, double lr, int rows) {
    for (blockIdx.x = 0; blockIdx.x < rows * nstarts; ++blockIdx.x)
        fit(x, y, w, starts, lo, hi, out, bins, nstarts, budget, patience, tolerance, lr);
}
"""


@lru_cache(maxsize=3)
def _compile(family):
    if not shutil.which("c++"):
        raise unittest.SkipTest("The single-lane harness needs a C++ compiler")
    with tempfile.TemporaryDirectory() as folder:
        library = Path(folder) / "adam.so"
        subprocess.run(["c++", "-std=c++14", "-O2", "-fPIC", "-shared", f"-DFAMILY={family}",
                        "-x", "c++", "-", "-o", str(library)], check=True,
                       input=_HOST + gpu_fused_adam._SOURCE + _WRAPPER, text=True)
        return ctypes.CDLL(str(library)).run


def _single_lane(case, rows, device, starts, max_steps, patience, stop_rel, learning_rate):
    arrays = [np.ascontiguousarray(a[rows]) for a in
              (case.x, case.y, case.weights, case.starts[:, :starts], case.lower, case.upper)]
    out = np.empty((len(rows), starts, case.starts.shape[-1] + 3))
    _compile(case.family)(*(ctypes.c_void_p(a.ctypes.data) for a in (*arrays, out)),
                          case.x.shape[1], starts, max_steps, patience, ctypes.c_double(stop_rel),
                          ctypes.c_double(learning_rate), len(rows))
    return out


def _case(family, sensor="c4"):
    x = np.tile(np.arange(-57., 60.), (3, 1))
    params = {1: [.7, 4.1], 3: [.16, .19, .7, 18., 4.1],
              5: [.09, .12, .15, .13, .7, 18., 33., 4.1]}[family]
    y = predict(x[0], np.array(params), family)
    counts = np.random.default_rng(42).poisson(8000 * y, size=x.shape)
    counts[1] = 0
    mask = np.ones_like(x, dtype=bool)
    mask[2, -15:] = False
    return build_case(counts, x, mask, np.zeros(3), sensor, family)


class FusedAdamTests(unittest.TestCase):
    def compare_torch(self):
        for sensor in ("c4", "c5"):
            for family in (1, 3, 5):
                with self.subTest(sensor=sensor, family=family):
                    case = _case(family, sensor)
                    options = dict(max_steps=64, patience=12)
                    expected = gpu_adaptive.fit_case(case, device="cpu", dtype="float64", **options)
                    result = gpu_fused_adam.fit_case(case, **options)
                    self.assertSetEqual(set(result), set(expected))
                    for key in ("params", "weighted_sse"):
                        np.testing.assert_allclose(result[key], expected[key], rtol=1e-8, atol=1e-9)
                    for key in ("status", "nfev", "start_index", "starts_attempted",
                                "starts_converged", "total_nfev"):
                        np.testing.assert_array_equal(result[key], expected[key])
                    np.testing.assert_array_equal(result["prediction_evaluations"], result["total_nfev"])
                    self.assertTrue(np.all(result["total_nfev"] <= result["dense_prediction_evaluations"]))

    @unittest.skipUnless(find_spec("torch"), "Torch unavailable")
    def test_single_lane_matches_torch(self):
        with patch.object(gpu_fused_adam, "_launch", _single_lane):
            self.compare_torch()

    @unittest.skipUnless(find_spec("torch"), "Torch unavailable")
    def test_cuda_matches_torch(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.compare_torch()

    def test_independent_patience_and_budget(self):
        case = _case(3)
        case.y[0] = predict(case.x[0], case.starts[0, 0], case.family)
        with patch.object(gpu_fused_adam, "_launch", _single_lane):
            result = gpu_fused_adam.fit_case(case, max_starts=1, max_steps=12, patience=5)
        np.testing.assert_array_equal(result["status"], [1, -2, 0])
        np.testing.assert_array_equal(result["nfev"], [6, 0, 13])
        np.testing.assert_array_equal(result["prediction_evaluations"], [6, 0, 13])
        np.testing.assert_array_equal(result["dense_prediction_evaluations"], [13, 13, 13])
        np.testing.assert_array_equal(result["start_index"], [0, -1, 0])

    def test_nonfinite_start_and_ineligible_rows(self):
        case = _case(5)
        case.starts[0, :, 0] = np.nan
        with patch.object(gpu_fused_adam, "_launch", _single_lane):
            result = gpu_fused_adam.fit_case(case, max_starts=2, max_steps=3)
        np.testing.assert_array_equal(result["status"], [-1, -2, 0])
        np.testing.assert_array_equal(result["total_nfev"], [2, 0, 8])
        self.assertEqual(result["start_index"][0], -1)
        empty = replace(case, eligible=np.zeros(3, dtype=bool))
        counts = gpu_fused_adam.fit_case(empty, score=lambda case, params, **kw: kw["total_nfev"])
        np.testing.assert_array_equal(counts, 0)

    def test_bad_settings_rejected(self):
        for kw in (dict(device="cpu"), dict(dtype="float32"), dict(max_steps=0),
                   dict(max_starts=0), dict(patience=0), dict(stop_rel=1), dict(learning_rate=np.nan)):
            with self.subTest(**kw), self.assertRaises(ValueError):
                gpu_fused_adam.fit_case(_case(1), **kw)
