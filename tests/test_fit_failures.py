"""Failure policy of the mandatory one-Gaussian reference fit."""

import unittest
from unittest.mock import patch

import numpy as np

from rtn.fit import _fit_batch, fit_gaussians_compare


class FitFailureTests(unittest.TestCase):
    def test_batch_keeps_failed_reference_in_place_and_skips_optional_models(self):
        samples = np.arange(60, dtype=np.float64).reshape(1, 1, -1)
        for camera in ('c4', 'c5'):
            with self.subTest(camera=camera):
                with patch('rtn.fit.curve_fit', side_effect=RuntimeError('solver rejected the reference')) as fit:
                    fitted, diagnostics = _fit_batch(samples, [(0, 0)], camera)
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(diagnostics, {('1g', 'RuntimeError'): 1})
                result, downgrades = fitted[0]
                self.assertEqual(result['idx'], (0, 0))
                self.assertEqual(result['best_model'], 'failed')
                self.assertEqual(result['failure_reason'], '1g.RuntimeError')
                self.assertEqual(downgrades, {})

    def test_direct_fit_distinguishes_degenerate_traces(self):
        for samples, reason in [(np.ones(50), 'constant_trace'), (np.full(50, np.nan), 'nonfinite_trace')]:
            with self.subTest(reason=reason):
                with patch('rtn.fit.curve_fit') as fit:
                    result, model = fit_gaussians_compare(samples, 'c5', plot=False)
                fit.assert_not_called()
                self.assertEqual(model, 'failed')
                self.assertEqual(result['failure_reason'], reason)
