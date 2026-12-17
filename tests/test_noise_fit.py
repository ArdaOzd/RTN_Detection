from tempfile import TemporaryDirectory
import unittest

import numpy as np

from codes.modular.noise_fit import ORDERS, build_solver, fit, subset, mixture_path
from codes.modular.noise_scores import KERNELS, mass, scores


class NoiseFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.solve = staticmethod(build_solver(temp.name))

    def test_exact_single_family_and_parallel_offsets(self):
        x = np.arange(-45., 46.)[None, :]
        for kernel in KERNELS:
            truth = np.array([[.25, 4.]])
            y = mass(x, truth, kernel)
            data = dict(left=np.full(257, -45.), offsets=np.arange(258)*x.size,
                        train=np.tile(y.ravel()*1e5, 257))
            p, status = fit(self.solve, data, "c4", kernel, 1, 3)
            np.testing.assert_allclose(p, np.tile(truth, (257, 1)), atol=5e-4)
            self.assertTrue((status > 0).all())

    def test_nested_fits_and_seven_peaks(self):
        x = np.arange(-90., 91.)[None, :]
        truth = np.array([[.2, 2.5, 15.5, .15, .12, 31., .09, .08, 46.5, .03, .06]])
        for kernel in KERNELS:
            y = mass(x, truth, kernel).ravel()
            data = dict(left=x[:, 0], offsets=np.array([0, x.size]), train=y*1e5, test=y*1e4)
            prev, loss = None, 1e5
            for order in ORDERS:
                prev, _ = fit(self.solve, data, "c5", kernel, order, 1, prev)
                score = scores(data, prev, kernel)
                self.assertLessEqual(score["train_nll"][0], loss + 1e-8)
                loss = score["train_nll"][0]
            np.testing.assert_allclose(prev, truth, atol=.002)
            self.assertLess(score["tv"][0], 1e-5)

    def test_support_and_input_validation(self):
        data = dict(left=np.array([-1., -2., 0.]), offsets=np.array([0, 3, 8, 9]),
                    train=np.array([3, 6, 3, 1, 0, 8, 0, 1, 12]), test=np.ones(9))
        reduced = subset(data, np.array([True, False, True]))
        np.testing.assert_array_equal(reduced["offsets"], [0, 3, 4])
        np.testing.assert_array_equal(reduced["train"], [3, 6, 3, 12])
        for bad in ({"train": np.zeros(9)}, {"offsets": np.array([0, 1, 1, 9])}):
            with self.assertRaises(ValueError):
                fit(self.solve, {**data, **bad}, "c4", "gaussian", 1, 1)

    def test_wide_satellites_do_not_require_a_spurious_seventh_peak(self):
        x = np.arange(-125., 126.)[None, :]
        truth = np.array([[0, 3, 33, .04, .04, 65, .02, .02]])
        p = mass(x, truth, "gaussian")[0]
        data = dict(left=x[:, 0], offsets=np.array([0, x.size]))
        for key, n in (("train", 8000), ("test", 2000)):
            y = np.round(p*n)
            y[125] += n - y.sum()
            data[key] = y
        single, _ = fit(self.solve, data, "c5", "gaussian", 1, 1)
        fits = mixture_path(self.solve, data, "c5", "gaussian", 1, single)
        losses = [scores(data, fits[k][0], "gaussian") for k in (3, 5, 7)]
        self.assertLess(losses[1]["tv"][0], .015)
        self.assertLess(16000*(losses[1]["train_nll"][0]-losses[2]["train_nll"][0]), 3*np.log(8000))
