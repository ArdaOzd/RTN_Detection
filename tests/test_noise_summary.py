import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from rtn.processing import uuid7
from scripts.noise_study import compare
from scripts.noise_summary import collect_models
import numpy as np

from scripts.noise_summary import choose, compare_groups, contrast


class SummaryTests(unittest.TestCase):
    def test_choice_preserves_all_columns_and_breaks_ties_toward_lower_order(self):
        a = dict(order=np.array([1, 1, 1]), criterion=np.array([3., 1., 1.]), tv=np.array([.1, .2, .3]))
        b = dict(order=np.array([3, 3, 3]), criterion=np.array([1., 3., 1.]), tv=np.array([.4, .1, .1]))
        selected = choose([a, b])
        np.testing.assert_array_equal(selected["order"], [3, 1, 1])
        np.testing.assert_array_equal(selected["tv"], [.4, .2, .3])

    def test_block_contrasts_and_no_descriptive_bayes(self):
        n = 512
        mask = np.arange(n) % 2 == 0
        data = dict(historical=np.where(mask, 3, 0), train_reject=mask, reject=mask)
        base = dict(limited=np.zeros(n, bool), distinct=np.ones(n, bool), order=np.ones(n),
                    sse=np.ones(n), tv=np.full(n, .5), nll=np.ones(n))
        trial = dict(base, tv=np.where(mask, .25, 1.))
        info = contrast(trial, base, mask, np.ones((10, 256)))
        self.assertEqual(info["wins"], 256)
        self.assertEqual(info["ci_low"], -.25)
        self.assertEqual(info["ci_high"], -.25)
        rows = list(compare_groups(data, {"gaussian": {"1": base}}, {}, descriptive=True))
        self.assertEqual([r["cohort"] for r in rows], ["full-pass", "full-reject", "prior-3G"])
        self.assertTrue(all(r["prediction"] == "fit" for r in rows))

    def test_complete_order_selection_excludes_unfitted_pixels(self):
        x = np.arange(-45., 46.)
        base = np.rint(200 * np.exp(-.5 * (x / 3)**2))
        train = np.concatenate([base, .8*base + .2*np.roll(base, 15), .8*base + .2*np.roll(base, 20)])
        data = dict(pixel=np.arange(3), left=np.full(3, -45.), offsets=np.arange(4)*len(x),
                    train=train, test=train, historical=np.array([0, 3, 0]),
                    reject=np.array([False, True, False]), train_reject=np.array([False, True, True]))
        ids = dict(run_id=uuid7(), job_id=uuid7(), experiment_id=uuid7())
        with TemporaryDirectory() as work:
            folder = Path(work)
            records, _ = compare(data, "c4", folder, 1, ids)
            models = collect_models(folder, data, dict(**ids, records=records, train_frames=int(base.sum())))
        self.assertEqual(models["adaptive"]["bic7"]["order"][0], 1)
        self.assertEqual(models["gaussian"]["bic7"]["order"][1], 3)
        rows = list(compare_groups(data, models, ids))
        self.assertTrue(all(np.isfinite(row["tv"]) for row in rows))
        self.assertTrue(all(sum(row[f"k{k}"] for k in (1, 3, 5, 7)) == row["n"] for row in rows))
