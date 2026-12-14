"""Exercise the shared refinement policy with solver-study scheduling."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from codes.modular.common_fit import predict
from codes.modular.compare import fit
from codes.modular.compare_data import digest, pack_histograms, read_json, save_json, save_npz
from codes.modular.refine import _run_strategy, refine
from codes.modular.science import _read_archive


def _histograms():
    lengths = [84, 72, 64, 80, 100]
    left = np.full(len(lengths), -30.0)
    params = np.array([0.11, 0.17, 0.0, 15.0, 4.5])
    counts = [np.rint(8_000 * predict(start + np.arange(length), params, 3)).astype(np.uint32)
              for start, length in zip(left, lengths, strict=True)]
    hist = pack_histograms(left, counts)
    hist["test_counts"] = hist["counts"] // 3
    hist["train_counts"] = hist["counts"] - hist["test_counts"]
    return hist


class SolverRefineTests(unittest.TestCase):
    def test_cpu_study_matches_legacy_and_defaults_to_full_cohort(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            prepared, baseline = root / "prepared", root / "baseline"
            prepared.mkdir()
            coords = np.column_stack((np.zeros(5, dtype=int), np.arange(5)))
            save_npz(prepared / "screen.npz", {
                "coords": coords, "sensor_coords": coords,
                "split": np.array([0, 1, 0, 1, 0]), "centered_median": np.zeros((1, 5)),
            })
            save_npz(prepared / "hist.npz", _histograms())
            save_json(prepared / "metadata.json", {
                "sensor": "c4",
                "artifact_sha256": {name: digest(prepared / name) for name in ("screen.npz", "hist.npz")},
            })
            fit(prepared, "cpu", 5, baseline, batch_size=2, backend_options={"max_nfev": 1})
            policy = Path(__file__).resolve().parents[1] / "codes" / "modular" / "refinement_policy_v2.json"
            legacy, study = root / "legacy", root / "study"
            refine(prepared, baseline, policy, legacy, scope="all")
            metadata = read_json(baseline / "metadata.json")
            save_json(baseline / "metadata.json", {**metadata, "execution": {}})
            with patch("codes.modular.refine.allocation", return_value=2):
                result = refine(prepared, baseline, policy, study)
                with self.assertRaisesRegex(ValueError, "scheduler CPU grant"):
                    refine(prepared, baseline, policy, root / "oversubscribed", workers=3)
            self.assertEqual(result["workers"], 2)
            self.assertEqual(result["refinement_scope"], "all")
            self.assertEqual(result["refinement_candidate_count"], 5)
            self.assertGreater(result["refinement_diagnostics"]["3"]["residual"]["attempted"], 0)
            self.assertEqual(result["refinement_diagnostics"]["3"]["nested"]["scanned"], 5)
            self.assertEqual(result["refinement_diagnostics"]["5"]["residual"]["scanned"], 5)
            for archive in ("fits.npz", "trials.npz"):
                expected, got = (_read_archive(directory, archive) for directory in (legacy, study))
                self.assertEqual(expected.keys(), got.keys())
                for key in expected:
                    np.testing.assert_array_equal(got[key], expected[key], err_msg=key)

    def test_gpu_dispatch_packs_selected_rows_across_scan_chunks_and_resumes(self):
        hist = _histograms()
        base = {"candidate_index": np.arange(5), "g3_weighted_sse": np.array([np.inf, 0, np.inf, 0, np.inf])}
        groups = [np.array([2, 1]), np.array([3, 0]), np.array([4])]
        anchors = np.broadcast_to(np.array([0, 4.5]), (5, 2))
        options = {"backend": "adam", "execution": {}, "sensor": "c4", "fit_split": "train",
                   "backend_options": {}, "review": "none"}
        observed_widths = []

        def fake_solver(backend, case, settings, *, score):
            self.assertEqual(backend, "adam")
            self.assertEqual(settings, {})
            observed_widths.append(case.mask.sum(axis=1).tolist())
            size = len(case.eligible)
            return score(case, case.starts[:, 0], status=np.ones(size), converged=np.ones(size, dtype=bool),
                         nfev=np.ones(size), start_index=np.zeros(size), total_nfev=np.ones(size))

        with TemporaryDirectory() as work:
            args = (base, hist, np.zeros(5), groups, anchors, np.zeros(5, dtype=np.uint8), 3,
                    "residual", {"projection_margin": 0.01}, options, Path(work), None, 1, 2)
            with patch("codes.modular.refine.solve_gpu", side_effect=fake_solver):
                trial = _run_strategy(*args)
            with patch("codes.modular.refine.solve_gpu", side_effect=AssertionError("fit checkpoint was skipped")):
                resumed = _run_strategy(*args)

        self.assertEqual(observed_widths, [[64, 84], [100]])
        np.testing.assert_array_equal(trial["rows"], [0, 2, 4])
        np.testing.assert_array_equal(trial["scan_rows"], np.arange(5))
        np.testing.assert_array_equal(trial["scan_trigger_flags"], [2, 0, 2, 0, 2])
        np.testing.assert_allclose(trial["weighted_sse"], trial["seed_weighted_sse"][:, 0])
        self.assertTrue(np.isfinite(trial["heldout_weighted_sse"]).all())
        for key in trial:
            np.testing.assert_array_equal(trial[key], resumed[key], err_msg=key)
