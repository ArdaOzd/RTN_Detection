import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.special import ndtr

from codes.modular.compare_data import digest, save_json, save_npz
from codes.modular.noise_fit import ORDERS, subset
from codes.modular.noise_scores import scores
from codes.modular.noise_width import _refit, check_widths
from rtn.processing import uuid7


def _counts(x, centers, weights, sd, n):
    offset = x - np.asarray(centers)[:, None]
    widths = np.asarray(sd)[:, None]
    prob = weights @ (ndtr((offset + .5) / widths) - ndtr((offset - .5) / widths))
    counts = np.rint(n * prob).astype(int)
    counts[len(x) // 2] += n - counts.sum()
    return counts


def _study(folder):
    # The first row is unscreened, the second is full-only, and the third favors 1G.
    target = np.array([3, 5, 1] + [3] * 26 + [7] * 2)
    row = np.arange(len(target))
    x = np.arange(-75, 76)
    centers = [0, -16, 16, -32, 32, -48, 48]

    def counts(k):
        return _counts(x, centers[:k], [1 - .1 * (k - 1)] + [.1] * (k - 1), [2.] * k, 8000)

    train = np.concatenate([counts(k) for k in target])
    data = dict(pixel=row + 512, reject=(row % 2 == 1), train_reject=(row >= 2),
                left=np.full(len(row), x[0]), offsets=np.arange(len(row) + 1) * len(x),
                train=train, test=train.copy())
    ids = dict(experiment_id=uuid7(), job_id=uuid7(), run_id=uuid7())
    save_npz(folder / "inputs.npz", dict(**data, **ids))
    records = {}
    for order in ORDERS:
        selected = row >= 0 if order == 1 else data["train_reject"] | data["reject"]
        params = np.tile([0., 2.] + [16., 0., 0.] * (order // 2), (selected.sum(), 1))
        for pair in range(order // 2):
            params[:, 2 + 3 * pair] = 16. * (pair + 1)
            params[target[selected] >= 3 + 2 * pair, 3 + 3 * pair:5 + 3 * pair] = .1
        path = folder / f"gaussian-{order}.npz"
        save_npz(path, dict(**ids, pixel=data["pixel"][selected], params=params,
                            status=np.ones(selected.sum()), **scores(subset(data, selected), params, "gaussian")))
        records[path.stem] = dict(sha256=digest(path))
    save_json(folder / "study.json", dict(**ids, camera="c5", acquisition={}, commit="synthetic",
              inputs_sha256=digest(folder / "inputs.npz"), train_frames=8000, test_frames=8000, records=records))
    return ids


class NoiseWidthTests(unittest.TestCase):
    def test_polished_control_and_independent_sds_use_only_training(self):
        x = np.arange(-80, 81)
        centers = [0., -20., 20.]
        widths = [1.5, 2.5, 3.5]
        weights = [.6, .2, .2]
        train = _counts(x, centers, weights, widths, 50000)
        test = _counts(x, centers, weights, [2.5] * 3, 50000)
        params = np.array([0., 5., 20., .2, .2])
        row = _refit(x, train, test, params)
        self.assertEqual(row["centers"], centers)
        self.assertEqual(row["weights"], weights)
        np.testing.assert_allclose(row["separate_sd"], widths, atol=.01)
        self.assertLess(row["shared_train_nll"], row["saved_train_nll"])
        self.assertLess(row["separate_train_nll"], row["shared_train_nll"])
        self.assertGreater(row["separate_tv"], row["shared_tv"])
        self.assertGreater(row["separate_nll"], row["shared_nll"])
        matched = _refit(x, train, train, params)
        self.assertEqual(row["separate_sd"], matched["separate_sd"])
        self.assertEqual(row["shared_sd"], matched["shared_sd"])
        self.assertLess(matched["separate_tv"], matched["shared_tv"])
        self.assertLess(matched["separate_nll"], matched["shared_nll"])

    def test_overflow_mass_and_inactive_components(self):
        row = _refit(np.array([.5]), np.array([15]), np.array([5]), np.array([0., 2., 12., 0., 0.]))
        for label in ("shared", "separate"):
            observed_mass = ndtr(1 / .75) - .5
            self.assertAlmostEqual(row[label + "_tv"], 1 - observed_mass)
            self.assertAlmostEqual(row[label + "_nll"], -np.log(observed_mass))

    def test_training_bic_strata_sampling_and_missing_order(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            ids = _study(folder)
            result = check_widths(folder)
            self.assertEqual(result, check_widths(folder))
        json.dumps(result, allow_nan=False)
        for key, value in ids.items():
            self.assertEqual(result["source"][key], value)
        three, five, seven = (result["records"][k] for k in ("3", "5", "7"))
        self.assertEqual(three["eligible"], 26)
        self.assertEqual(three["n"], 24)
        sample = {row["pixel"] for row in three["samples"]}
        self.assertEqual(len(sample), 24)
        self.assertTrue(sample <= set(range(515, 541)))
        self.assertEqual(five, dict(eligible=0, n=0, samples=[]))
        self.assertEqual({row["pixel"] for row in seven["samples"]}, {541, 542})
        self.assertEqual(seven["n"], 2)
        for group in (three, seven):
            for key in ("nll", "tv"):
                delta = [r["separate_" + key] - r["shared_" + key] for r in group["samples"]]
                self.assertAlmostEqual(group[key + "_delta"], np.mean(delta))
                self.assertEqual(group[key + "_wins"], sum(d < -1e-12 for d in delta))
                self.assertEqual(group[key + "_losses"], sum(d > 1e-12 for d in delta))
