import unittest
from unittest.mock import patch

import numpy as np
from scipy import stats
from scipy.integrate import quad

from codes.modular.noise_scores import KERNELS, cdf, mass, pdf, scores


_REFERENCE = {
    "gaussian": stats.norm(),
    "student8": stats.t(8),
    "student30": stats.t(30),
    "student60": stats.t(60),
    "logistic": stats.logistic(),
    "power18": stats.gennorm(1.8),
    "power22": stats.gennorm(2.2),
}


def _reference_scores(dist, left, train, test, params):
    """Direct calculation for one five-component histogram with two tail bins."""
    center, sd, inner, a, b, outer, c, d = params
    locations = [center, center - inner, center + inner, center - outer, center + outer]
    weights = [1 - a - b - c - d, a, b, c, d]
    edges = left - 0.5 + np.arange(len(train) + 1)
    scale = sd / dist.std()
    cumulative = sum(w * dist.cdf((edges - mu) / scale) for mu, w in zip(locations, weights))
    probability = np.diff(np.r_[0, cumulative, 1])
    observed = np.r_[0, test / test.sum(), 0]
    fitted = np.r_[0, train / train.sum(), 0]
    alpha = 4 * train.sum() * probability
    posterior = (alpha + np.r_[0, train, 0]) / (alpha.sum() + train.sum())
    return {
        "tv": np.abs(probability - observed).sum() / 2,
        "nll": -observed @ np.log(probability),
        "sse": np.sum((probability - observed) ** 2),
        "train_nll": -fitted @ np.log(probability),
        "bayes_tv": np.abs(posterior - observed).sum() / 2,
        "bayes_nll": -observed @ np.log(posterior),
        "bayes_sse": np.sum((posterior - observed) ** 2),
    }


class NoiseScoresTests(unittest.TestCase):
    def test_unit_variance_kernels(self):
        self.assertEqual(KERNELS, tuple(_REFERENCE))
        z = np.linspace(-3, 3, 15).reshape(3, 5)
        for kernel, dist in _REFERENCE.items():
            with self.subTest(kernel=kernel):
                sd = dist.std()
                np.testing.assert_allclose(cdf(z, kernel), dist.cdf(z * sd), atol=2e-15, rtol=2e-13)
                np.testing.assert_allclose(pdf(z, kernel), sd * dist.pdf(z * sd), rtol=2e-13)

    def test_extreme_bins_on_both_sides_match_density_integral(self):
        for kernel, dist in _REFERENCE.items():
            with self.subTest(kernel=kernel):
                x = {"student8": 500, "student30": 30, "student60": 30, "logistic": 30}.get(kernel, 12)
                sd = dist.std()
                expected, _ = quad(lambda t: sd * dist.pdf(t * sd), x - 0.5, x + 0.5,
                                   epsabs=1e-300, epsrel=1e-12)
                self.assertGreater(expected, 0)
                self.assertLess(expected, np.finfo(float).eps)
                actual = mass([[-x, x]], [[0, 1]], kernel)
                np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=0)
                self.assertGreater(cdf(-x, kernel), 0)

    def test_asymmetric_weights_and_unordered_grids(self):
        x = np.array([[0, 2.5, -2.5, 0.4], [-1, -3, 1, 0]])
        params = np.array([[0, 1.3, 2.5, 0.15, 0.75], [-1, 0.6, 2, 1, 0]])
        for kernel, dist in _REFERENCE.items():
            with self.subTest(kernel=kernel):
                expected = np.zeros_like(x)
                for i, (mu, sd, shift, wl, wr) in enumerate(params):
                    for center, weight in ((mu, 1 - wl - wr), (mu - shift, wl), (mu + shift, wr)):
                        edges = x[i, :, None] + [-0.5, 0.5]
                        cumulative = dist.cdf((edges - center) * dist.std() / sd)
                        expected[i] += weight * np.diff(cumulative, axis=1).ravel()
                np.testing.assert_allclose(mass(x, params, kernel), expected, atol=2e-15, rtol=2e-13)

    def test_ragged_scores_and_split_rows(self):
        data = {
            "left": np.array([3.5, -3, -2.25]),
            "offsets": np.array([0, 1, 5, 12]),
            "train": np.array([2, 1, 0, 4, 6, 2, 1, 0, 2, 4, 0, 6]),
            "test": np.array([1, 0, 3, 4, 1, 0, 3, 1, 1, 2, 0, 0]),
        }
        params = np.array([[3, 2, 1, 0.1, 0.25, 2, 0.11, 0.04],
                           [-1, 1.1, 1.5, 0.2, 0.1, 3, 0.05, 0.2],
                           [0.6, 1.4, 2.3, 0.3, 0.1, 3.1, 0, 0.13]])
        for kernel, dist in _REFERENCE.items():
            with self.subTest(kernel=kernel):
                expected = []
                for i, row in enumerate(params):
                    bins = slice(*data["offsets"][i:i + 2])
                    expected.append(_reference_scores(dist, data["left"][i], data["train"][bins],
                                                      data["test"][bins], row))
                full = scores(data, params, kernel)
                with patch("codes.modular.noise_scores._BATCH_BINS", 3):
                    split = scores(data, params, kernel)
                self.assertEqual(set(full), set(expected[0]))
                for key in full:
                    np.testing.assert_allclose(full[key], [r[key] for r in expected], rtol=2e-13)
                    np.testing.assert_allclose(split[key], full[key], rtol=2e-15)

    def test_log_floor_applies_only_to_log_scores(self):
        data = {"left": [1000], "offsets": [0, 2], "train": [1, 0], "test": [0, 3]}
        result = scores(data, [[0, 1]], "gaussian")
        for key in ("nll", "train_nll", "bayes_nll"):
            np.testing.assert_allclose(result[key], -np.log(1e-300))
        np.testing.assert_allclose(result["tv"], 1)
        np.testing.assert_allclose(result["sse"], 2)
        np.testing.assert_allclose(result["bayes_sse"], 1 + 0.2**2 + 0.8**2)

    def test_empty_population_and_invalid_inputs(self):
        data = {"left": [], "offsets": [0], "train": [], "test": []}
        result = scores(data, np.empty((0, 2)), "gaussian")
        self.assertTrue(all(v.shape == (0,) for v in result.values()))
        data = {"left": [0], "offsets": [0, 1], "train": [1], "test": [1]}
        for invalid in ({"offsets": [0, 2]}, {"test": [0]}, {"train": [-1]}, {"left": [np.nan]}):
            with self.assertRaises(ValueError):
                scores({**data, **invalid}, [[0, 1]], "gaussian")
        for invalid in ([0, 0], [1, 2, 3], [0, 1, 2, 0.6, 0.6], [0, 1, 2, -0.1, 0]):
            with self.assertRaises(ValueError):
                mass([[0]], [invalid], "gaussian")
