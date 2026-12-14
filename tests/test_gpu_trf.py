"""Small SciPy parity checks for the fused CUDA trust-region fitter."""

import ctypes
from functools import lru_cache
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from codes.modular import gpu_trf
from codes.modular.common_fit import build_case, predict
from codes.modular.cpu_fit import fit_cpu


# Compile the same solver with one lane and no CUDA dependencies for CI.
# Only the production CUDA test exercises warp reductions and the driver.
_HOST = """
#include <cmath>
using namespace std;
#define __device__
#define __global__
#define __shared__
#define __syncwarp()
#define __shfl_down_sync(mask, v, delta) 0.
constexpr int warpSize = 1;
struct Id { int x; };
Id blockIdx, threadIdx;
"""
_WRAPPER = """
extern "C" void run(double *x, double *y, double *w, double *starts,
                    double *lo, double *hi, double *out, int bins,
                    int nstarts, int budget, int rows) {
    for (blockIdx.x = 0; blockIdx.x < rows * nstarts; ++blockIdx.x)
        fit(x, y, w, starts, lo, hi, out, bins, nstarts, budget);
}
"""


@lru_cache(maxsize=3)
def _compile(family):
    if not shutil.which("c++"):
        raise unittest.SkipTest("The single-lane test harness needs a C++ compiler")
    with tempfile.TemporaryDirectory() as folder:
        library = Path(folder) / "trf.so"
        subprocess.run(["c++", "-std=c++14", "-O2", "-fPIC", "-shared", f"-DFAMILY={family}",
                        "-x", "c++", "-", "-o", str(library)], check=True,
                       input=_HOST + gpu_trf._SOURCE + _WRAPPER, text=True)
        return ctypes.CDLL(str(library)).run


def _single_lane(case, rows, device, budget):
    arrays = [np.ascontiguousarray(a[rows]) for a in
              (case.x, case.y, case.weights, case.starts, case.lower, case.upper)]
    _, starts, params = case.starts.shape
    out = np.empty((len(rows), starts, params + 3))
    _compile(case.family)(*(ctypes.c_void_p(a.ctypes.data) for a in (*arrays, out)),
                          case.x.shape[1], starts, budget, len(rows))
    return out


def _case(family, sensor):
    x = np.broadcast_to(np.arange(-100., 101.), (3, 201)).copy()
    params = {1: [0.7, 4.1], 3: [0.16, 0.19, 0.7, 18., 4.1],
              5: [0.09, 0.12, 0.15, 0.13, 0.7, 18., 33., 4.1]}[family]
    y = predict(x[0], np.array(params), family)
    counts = np.random.default_rng(42).poisson(8000 * y, size=x.shape)
    counts[1] = 0
    mask = np.ones_like(x, dtype=bool)
    mask[2, 170:] = False
    return build_case(counts, x, mask, [0., 0., 0.], sensor, family)


class TrustRegionTests(unittest.TestCase):
    def compare_families(self):
        for sensor in ("c4", "c5"):
            for family in (1, 3, 5):
                with self.subTest(sensor=sensor, family=family):
                    case = _case(family, sensor)
                    expected = fit_cpu(case)
                    actual = gpu_trf.fit_case(case)
                    self.assertSetEqual(set(actual), set(expected))
                    for key in ("weighted_sse", "params"):
                        np.testing.assert_allclose(actual[key], expected[key], rtol=2e-5, atol=1e-6)
                    for key in ("converged", "starts_attempted", "active_bounds"):
                        np.testing.assert_array_equal(actual[key], expected[key])
                    self.assertEqual(actual["status"][1], -2)
                    self.assertTrue(np.all(actual["nfev"] <= actual["total_nfev"]))

    def test_single_lane_matches_scipy(self):
        with patch.object(gpu_trf, "_launch", _single_lane):
            self.compare_families()

    def compare_unobserved_lobes(self):
        # With 29–31 observed bins and initial shifts as large as 99,
        # several shift columns are indistinguishable from zero.
        x = np.tile(np.arange(-15., 16.), (2, 1))
        target = predict(x, np.array([[.13, 3.8], [.31, 3.]]), 1)
        counts = np.random.default_rng(42).poisson(1e4 * target)
        mask = np.ones_like(x, bool)
        mask[0, -2:] = False
        for family in (3, 5):
            with self.subTest(family=family):
                case = build_case(counts, x, mask, np.zeros(2), "c5", family)
                result = gpu_trf.fit_case(case)
                np.testing.assert_array_equal(result["starts_converged"], case.starts.shape[1])
                np.testing.assert_allclose(result["weighted_sse"], fit_cpu(case)["weighted_sse"], rtol=1e-6)

    def test_unobserved_lobes_keep_all_starts(self):
        with patch.object(gpu_trf, "_launch", _single_lane):
            self.compare_unobserved_lobes()

    def test_reflection_and_nearly_coincident_lobes(self):
        x = np.tile(np.arange(-100., 101.), (3, 1))
        params = np.array([[.13, .14, .12, .19, .4, 14., 14.05, 3.8],
                           [.2, .02, .08, .19, .7, 17., 28., 2.1],
                           [.05, .05, .08, .1, 7., 9., 12., 6.]])
        counts = np.random.default_rng(42).poisson(30000 * predict(x, params, 5))
        case = build_case(counts, x, np.ones_like(x, bool), np.zeros(3), "c4", 5)
        with patch.object(gpu_trf, "_launch", _single_lane):
            actual = gpu_trf.fit_case(case)
        expected = fit_cpu(case)
        np.testing.assert_allclose(actual["weighted_sse"], expected["weighted_sse"], rtol=1e-6)
        self.assertTrue(actual["active_bounds"].any())
        np.testing.assert_array_equal(actual["active_bounds"], expected["active_bounds"])

    def test_cuda_matches_scipy(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.compare_families()
        self.compare_unobserved_lobes()

    def test_budget_and_invalid_starts(self):
        case = _case(3, "c4")
        case.starts[0, 0, 0] = -1
        case.starts[2, :, 0] = -1
        with patch.object(gpu_trf, "_launch", _single_lane):
            result = gpu_trf.fit_case(case, max_nfev=1)
        expected = fit_cpu(case, max_nfev=1)
        for key in ("params", "nfev", "total_nfev", "status", "starts_attempted",
                    "starts_converged", "start_index"):
            np.testing.assert_allclose(result[key], expected[key])

    def test_no_cpu_fallback(self):
        case = _case(1, "c5")
        with self.assertRaises(ValueError):
            gpu_trf.fit_case(case, device="cpu")
        with self.assertRaises(ValueError):
            gpu_trf.fit_case(case, max_nfev=0)
        case.eligible[:] = False
        result = gpu_trf.fit_case(case)
        np.testing.assert_array_equal(result["status"], -2)
        status = gpu_trf.fit_case(case, score=lambda case, params, **kwargs: kwargs["status"])
        np.testing.assert_array_equal(status, result["status"])
