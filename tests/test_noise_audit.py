import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult

from codes.modular.compare_data import digest, save_json, save_npz
from codes.modular.noise_audit import _polish, audit
from codes.modular.noise_fit import subset
from codes.modular.noise_scores import scores
from rtn.processing import uuid7


def _study(folder):
    row = np.arange(22)
    ids = dict(run_id=uuid7())
    data = dict(pixel=row + 512, reject=(row % 2 == 0), train_reject=(row >= 7),
                left=-1.5 + .5 * (row % 3), offsets=np.arange(len(row) + 1) * 3,
                train=np.tile([1, 3, 2], len(row)), test=np.tile([1, 2, 0], len(row)))
    save_npz(folder / "inputs.npz", dict(**data, **ids))
    records = {}
    for order in (1, 3, 5, 7):
        chosen = row >= 0 if order == 1 else data["train_reject"] | data["reject"]
        counts = subset(data, chosen)
        params = np.tile([0., 2.] + [9., .1, .1] * (order // 2), (chosen.sum(), 1))
        for kernel in ("gaussian", "student30", "power18"):
            name = f"{kernel}-{order}"
            path = folder / f"{name}.npz"
            status = np.where(row[chosen] <= 9, -1, 1)
            save_npz(path, dict(**ids, pixel=data["pixel"][chosen], status=status, params=params,
                                **scores(counts, params, kernel)))
            records[name] = dict(sha256=digest(path))
    meta = dict(**ids, camera="c5", acquisition={}, commit="synthetic", train_frames=6, test_frames=3,
                inputs_sha256=digest(folder / "inputs.npz"), records=records)
    save_json(folder / "study.json", meta)
    return meta


class NoiseAuditTests(unittest.TestCase):
    def test_slsqp_optimizes_training_even_when_tv_worsens(self):
        x = np.arange(-10, 11)
        train = np.rint(500 * np.exp(-.5 * ((x - 2) / 2)**2))
        test = np.rint(500 * np.exp(-.5 * (x / 2)**2))
        row = _polish(x, train, test, np.array([0., 2.]), "gaussian", "c4")
        self.assertEqual(row["slsqp_status"], 0)
        self.assertTrue(row["accepted"])
        self.assertGreater(row["train_nll_before"] - row["train_nll_after"], .4)
        self.assertGreater(row["tv_after"] - row["tv_before"], .3)

    def test_infeasible_and_worse_candidates_keep_saved_scores(self):
        x = np.arange(-4, 5)
        counts = np.ones_like(x)
        saved = np.array([0., 3., 10., .1, .1, 20., .1, .1])
        for candidate in ([0., 3., 10., .25, .25, 20., .25, .25],
                          [0., 3., 60., 0., 0., 20., 0., 0.],
                          [5., .75, 10., .1, .1, 20., .1, .1]):
            result = OptimizeResult(x=np.array(candidate), status=9)
            with patch("codes.modular.noise_audit.minimize", return_value=result):
                row = _polish(x, counts, counts, saved, "power18", "c4")
            self.assertFalse(row["accepted"])
            self.assertEqual(row["train_nll_before"], row["train_nll_after"])
            self.assertEqual(row["tv_before"], row["tv_after"])

    def test_paired_pixels_and_additional_flagged_rows(self):
        def unchanged(loss, x, **kwargs):
            return OptimizeResult(x=x, status=0)

        with TemporaryDirectory() as work, patch("codes.modular.noise_audit.minimize", unchanged):
            folder = Path(work)
            meta = _study(folder)
            result = audit(folder)
            self.assertEqual(result, audit(folder))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["source"]["run_id"], meta["run_id"])
        self.assertEqual(set(result["records"]), set(meta["records"]))
        self.assertEqual(result["summary"]["random"]["successes"], 12 * 12)
        self.assertEqual(result["summary"]["flagged"]["n"], 4 * 12)
        self.assertEqual(result["summary"]["random"]["abs_tv_delta_gt_1e_4"], 0)
        for record in result["records"].values():
            rows = record["samples"]
            self.assertEqual([r["pixel"] for r in rows[:12]], result["random_pixels"])
            self.assertTrue(all(r["train_reject"] for r in rows[:12]))
            self.assertTrue(all(r["status"] < 0 for r in rows[12:]))
            self.assertEqual(len({r["pixel"] for r in rows}), 16)

    def test_rejects_reordered_fit_rows_even_if_checksum_updated(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            meta = _study(folder)
            path = folder / "gaussian-1.npz"
            with np.load(path, allow_pickle=False) as archive:
                fits = dict(archive)
            fits["pixel"] = fits["pixel"][::-1]
            save_npz(path, fits)
            with self.assertRaisesRegex(ValueError, "Checksum"):
                audit(folder)
            meta["records"]["gaussian-1"]["sha256"] = digest(path)
            save_json(folder / "study.json", meta)
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                audit(folder)
