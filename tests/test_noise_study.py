from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from codes.modular.compare_data import digest
from scripts.noise_study import bundle, compare, score_chunks


class NoiseStudyTests(unittest.TestCase):
    def test_components_and_separate_cohorts(self):
        x = np.arange(-50., 51.)
        density = np.exp(-(x/4)**2/2)
        y = np.round(1000 * density / density.sum())
        rows = [y, y + np.roll(y, 15), y + np.roll(y, -15), y + np.roll(y, 29)]
        data = dict(left=np.full(4, -50.), offsets=np.arange(5) * len(x), pixel=np.arange(4),
                    train=np.concatenate(rows), test=np.concatenate(rows),
                    reject=np.array([False, True, True, False]), train_reject=np.array([False, False, True, True]))
        with TemporaryDirectory() as work:
            folder = Path(work)
            records, timing = compare(data, "c4", folder, 2, {"run_id": "test"})
            self.assertEqual(len(records), 28)
            data.update(historical=np.arange(4), median=np.ones(4))
            self.assertEqual(bundle(folder, data, {"camera": "c4"}, records), digest(folder / "bundle.npz"))
            with np.load(folder / "bundle.npz", allow_pickle=False) as table:
                self.assertEqual(table["gaussian_1"].shape, (4, 5))
                self.assertEqual(table["gaussian_7"].shape, (3, 14))
            self.assertGreater(timing["fit_s"], 0)
            for name, record in records.items():
                target = folder / (name + ".npz")
                self.assertEqual(digest(target), record["sha256"])
                with np.load(target) as fit:
                    expected = np.arange(4) if name.endswith("-1") else np.arange(1, 4)
                    np.testing.assert_array_equal(fit["pixel"], expected)
                    self.assertEqual(fit["run_id"], "test")

    def test_scoring_handles_chunk_boundaries(self):
        n = 1025
        data = dict(left=np.zeros(n), offsets=3*np.arange(n+1), train=np.ones(n*3), test=np.ones(n*3))
        scores = score_chunks(data, np.tile([0., 1.], (n, 1)), "gaussian", 2)
        np.testing.assert_array_equal(scores["tv"], np.full(n, scores["tv"][0]))
