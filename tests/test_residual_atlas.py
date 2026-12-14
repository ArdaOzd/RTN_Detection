"""Small analytic checks for the histogram atlas."""

import unittest
from math import erf, sqrt

import numpy as np

from codes.modular.residual_atlas import (
    CHECK, CLOSE, LARGE, density, diagnostics, paired_extremes, rate, resolved_modes,
    select, spatial_scores,
)


class ResidualAtlasTests(unittest.TestCase):
    def test_select_disjoint_extremes_then_cover_remaining_range(self):
        q = np.arange(120, dtype=float)
        sse = np.roll(q, 4)
        picks, qr, sr = select(q, sse)
        self.assertEqual(len(set(picks)), 100)
        np.testing.assert_array_equal(qr[picks[:10]], np.arange(1, 11))
        np.testing.assert_array_equal(sr[picks[10:20]], [1, 2, 3, 4, 15, 16, 17, 18, 19, 20])
        self.assertEqual((picks[20], picks[-1]), (103, 4))
        self.assertTrue(np.all(np.diff(picks[20:]) < 0))
        with self.assertRaises(ValueError):
            select(q[:99], sse[:99])

    def test_center_density_and_integrated_mass_have_different_roles(self):
        x = np.arange(-3, 4)
        model = dict(centers=[0], weights=[1.], sigma=2., q=.9)
        counts = np.array([4, 10, 15, 22, 16, 9, 4])
        diag = diagnostics(x, counts, counts // 2, counts - counts // 2, model)
        outside = 1 - erf(3.5 / (2 * sqrt(2)))
        self.assertAlmostEqual(diag["outside_pct"], 100 * outside)
        self.assertGreaterEqual(diag["tv_pct"] + 1e-10, diag["outside_pct"])
        self.assertEqual(diag["verdict"], CHECK)
        self.assertAlmostEqual(density(model, x)[3], 1 / sqrt(8 * np.pi))
        self.assertEqual(diag["modes"], [0.])
        self.assertEqual(diag["matched_modes"], 1)

    def test_modes_are_maxima_of_sum_and_scored_domain_only(self):
        model = dict(centers=[0, -1, 1], weights=[.6, .2, .2], sigma=2.)
        x = np.arange(-16, 17)
        self.assertEqual(resolved_modes(model, x), [0.])
        model["centers"] = [0, -10, 10]
        self.assertEqual(resolved_modes(model, x), [-10., 0., 10.])
        self.assertEqual(resolved_modes(model, x[12:-12]), [0.])
        self.assertEqual(rate(.9, -5., 0.), LARGE)
        self.assertEqual(rate(1.3, -3., .99), CLOSE)

    def test_sensor_parity_and_pair_matching(self):
        ij = np.indices((4, 4)).reshape(2, -1).T
        q = np.exp(np.tile([.1, .2, .4, .8], (4, 1)) * np.array([[1], [1], [-1], [-1]]))
        edges = spatial_scores(ij + [101, 2], q.ravel())
        self.assertEqual(edges["odd_even"]["n"], 8)
        self.assertAlmostEqual(edges["odd_even"]["r"], 1.)
        self.assertAlmostEqual(edges["even_odd"]["r"], -1.)
        row = dict(id="a", row=1, col=2, group="total", counts=[0, 3, 7, 4, 1], left=-2,
                   models={"trf": dict(centers=[0], weights=[1.], sigma=1.)})
        pairs = paired_extremes([row, dict(row, row=2, id="b"), dict(row, row=3, group="range")])
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0]["r"], 1.)
