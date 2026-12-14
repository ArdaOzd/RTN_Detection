"""Regression tests for the Torch least-squares fitting paths, including CPU Torch."""

import unittest

import numpy as np
from scipy.optimize import lsq_linear

from codes.modular.common_fit import build_case, predict
from codes.modular.cpu_fit import fit_cpu
from codes.modular.gpu_lm import _BoxWeights, fit_case

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is optional")
class GpuLeastSquaresTests(unittest.TestCase):
    def test_histogram_fits_match_scipy_and_preserve_missing_rows(self):
        rng = np.random.default_rng(42)
        for family, truth in (
            (1, [3, 4]), (3, [0.15, 0.2, 3, 23, 4]), (5, [0.1, 0.12, 0.08, 0.05, 3, 22, 44, 4]),
        ):
            x = np.arange(-100, 101, dtype=np.float64)
            exact = np.rint(50000 * predict(x, np.asarray(truth), family))
            x = np.broadcast_to(x, (3, x.size)).copy()
            counts = np.stack((exact, rng.poisson(exact), np.zeros_like(exact)))
            mask = np.ones(x.shape, dtype=bool)
            mask[:, :12] = False
            case = build_case(counts, x, mask, np.array([3, 3, 0]), "c4", family)
            reference = fit_cpu(case)
            for variable_projection in (False, True):
                with self.subTest(family=family, variable_projection=variable_projection):
                    result = fit_case(case, device="cpu", variable_projection=variable_projection)
                    np.testing.assert_allclose(result["weighted_sse"][:2], reference["weighted_sse"][:2], rtol=1e-7)
                    np.testing.assert_array_equal(result["converged"], [True, True, False])
                    np.testing.assert_array_equal(result["starts_attempted"], [case.starts.shape[1]] * 2 + [0])
                    self.assertTrue(np.all(result["params"][:2] >= case.lower[:2]))
                    self.assertTrue(np.all(result["params"][:2] <= case.upper[:2]))
                    self.assertTrue(np.isnan(result["params"][2]).all())
                    self.assertEqual(result["status"][2], -2)

    def test_box_projection_handles_fixed_and_coincident_lobes(self):
        rng = np.random.default_rng(17)
        design = rng.normal(size=(6, 32, 4))
        design[3:, :, 3] = design[3:, :, 2]
        target = (design @ np.array([-0.5, 0.4, 0.07, 0.02])) + 0.01 * rng.normal(size=(6, 32))
        lower = np.broadcast_to([0.01, 0.02, 0.01, 0.02], (6, 4)).copy()
        upper = np.broadcast_to([0.20, 0.19, 0.17, 0.15], (6, 4)).copy()
        tensor = torch.as_tensor(design)
        actual, _, _ = _BoxWeights(4, tensor, torch).solve(
            tensor, torch.as_tensor(target), torch.as_tensor(lower), torch.as_tensor(upper), torch
        )
        actual = actual.numpy()
        for matrix, expected_target, lo, hi, weights in zip(design, target, lower, upper, actual):
            projected = lsq_linear(matrix, expected_target, bounds=(lo, hi), method="bvls")
            np.testing.assert_allclose(weights[:2], [lo[0], hi[1]], atol=1e-13, rtol=0)
            np.testing.assert_allclose(matrix @ weights, matrix @ projected.x, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
