"""Exercise implicit Adam's start compaction and diagnostics on small histograms."""

from dataclasses import replace
from importlib.util import find_spec
import unittest

import numpy as np

from codes.modular.common_fit import build_case, predict
from codes.modular.gpu_adaptive import fit_case
from codes.modular.gpu_fit import fit_batch


def _histograms(family):
    x = np.broadcast_to(np.arange(-50.0, 68), (3, 118))
    params = {
        1: [[0, 4.5], [3, 6], [0, 4.5]],
        3: [[0.2, 0.2, 0, 30, 4.5], [0.04, 0.15, 3, 14, 6], [0.2, 0.2, 0, 30, 4.5]],
        5: [[0.05, 0.05, 0.1, 0.1, 0, 25, 49, 4.5],
            [0.04, 0.15, 0.09, 0.13, 3, 14, 20, 6],
            [0.05, 0.05, 0.1, 0.1, 0, 25, 49, 4.5]],
    }
    counts = 2_000 * predict(x, np.asarray(params[family]), family)
    mask = np.ones_like(x, dtype=bool)
    mask[1, :7] = False
    counts[2] = 0
    return counts, x, mask, np.zeros(len(x))


@unittest.skipUnless(find_spec("torch"), "Torch is optional for CPU-only RTN installations")
class AdaptiveAdamTests(unittest.TestCase):
    def test_compaction_preserves_dense_fit_for_every_family(self):
        settings = {"device": "cpu", "dtype": "float64", "max_steps": 96, "patience": 12}
        for family in (1, 3, 5):
            with self.subTest(family=family):
                histograms = _histograms(family)
                case = build_case(*histograms, "c4", family)
                expected = fit_batch(*histograms, "c4", family, **settings)
                got = fit_case(case, **settings)
                for key in expected:
                    np.testing.assert_allclose(got[key], expected[key], rtol=1e-10, atol=1e-10)
                np.testing.assert_array_equal(got["starts_attempted"], [case.starts.shape[1]] * 2 + [0])
                self.assertGreaterEqual(got["prediction_evaluations"][0], got["total_nfev"][0])
                self.assertLess(got["prediction_evaluations"][0], got["dense_prediction_evaluations"][0])
                self.assertEqual(got["prediction_evaluations"][2], 0)

    def test_nonfinite_start_exits_without_disrupting_survivors(self):
        case = build_case(*_histograms(3), "c5", 3)
        weights = case.weights.copy()
        weights[0] *= 1e20
        failed_row = replace(case, weights=weights)
        settings = {"device": "cpu", "max_steps": 48, "patience": 8, "max_starts": 3}
        expected = fit_case(case, **settings)
        got = fit_case(failed_row, **settings)
        self.assertEqual(got["status"][0], -1)
        self.assertEqual(got["start_index"][0], -1)
        self.assertEqual(got["total_nfev"][0], 3)
        self.assertEqual(got["prediction_evaluations"][0], 16 * 3)
        self.assertEqual(got["starts_attempted"][0], 3)
        np.testing.assert_array_equal(got["params"][1], expected["params"][1])
        self.assertEqual(got["nfev"][1], expected["nfev"][1])
