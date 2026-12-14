"""Small saved-fit checks for the solver benchmark verifier."""

from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from codes.modular.compare import fit
from codes.modular.compare_data import digest, read_json, save_json, save_npz
from codes.modular.refine import refine
from codes.modular.solver_metrics import FROZEN_POLICY, load_prepared, score_comparison, summarize, summarize_run
from codes.modular.verify_results import read_arrays


def prepare_fixture(directory):
    directory.mkdir(parents=True)
    split = np.array([0, 1, 0, 1], dtype=np.uint8)
    coords = np.array([[0, col] for col in range(len(split))])
    screen = {
        "candidate_mask": np.ones((1, len(coords)), dtype=bool),
        "coords": coords,
        "sensor_coords": coords,
        "split": split,
        "frame_test_mask": np.arange(60) >= 48,
        "centered_median": np.zeros((1, len(coords))),
    }
    save_npz(directory / "screen.npz", screen)
    train = np.array([0, 0, 1, 2, 4, 6, 8, 8, 7, 5, 4, 2, 1, 0, 0], dtype=np.uint32)
    test = np.array([0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0], dtype=np.uint32)
    hist = {
        "counts": np.tile(train + test, len(coords)),
        "train_counts": np.tile(train, len(coords)),
        "test_counts": np.tile(test, len(coords)),
        "offsets": np.arange(len(coords) + 1) * len(train),
        "left_center": np.full(len(coords), -7),
    }
    save_npz(directory / "hist.npz", hist)
    save_json(directory / "metadata.json", {
        "sensor": "c4",
        "candidate_count": len(coords),
        "origin": [0, 0],
        "bin_width_adu": 1,
        "frame_count": len(screen["frame_test_mask"]),
        "artifact_sha256": {name: digest(directory / name) for name in ("screen.npz", "hist.npz")},
    })


class SolverMetricsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.study, self.reference = root / "study", root / "reference"
        self.prepared = self.reference / "prepared/c4"
        self.output = self.study / "c4/cpu/heldout"
        prepare_fixture(self.prepared)
        fit(self.prepared, "cpu", 5, self.output, fit_split="train", pixel_split="heldout", backend_options={"max_nfev": 20})

    def test_partial_summary_and_reconstructed_scores(self):
        copytree(self.output, self.reference / "fits/holdout-r1/c4/cpu")
        verified = summarize(self.study, self.reference)
        cohort = verified["cameras"]["c4"]["heldout"]
        cpu = cohort["runs"]["cpu"]
        self.assertEqual(cpu["status"], "verified")
        self.assertEqual(cpu["scores"]["heldout_weighted_sse"]["selected"]["count"], 2)
        self.assertEqual(cpu["families"]["1"]["covariance_numerical_check"], 2)
        paired = cohort["comparisons"]["cpu"]["cpu"]
        self.assertEqual(paired["decisions"]["final"]["by_pixel_split"]["heldout"]["agreement"], 2)
        self.assertEqual(paired["scores"]["heldout_weighted_sse"]["selected"]["difference"], 0)
        self.assertIn("c4/heldout/runs/varpro", verified["missing"])
        self.assertEqual(verified["anomalies"], [])

    def test_detects_rehashed_corrupt_score(self):
        archive = self.output / "fits.npz"
        arrays = read_arrays(archive)
        arrays["g1_heldout_weighted_sse"][0] += 5
        save_npz(archive, arrays)
        metadata_path = self.output / "metadata.json"
        metadata = read_json(metadata_path)
        metadata["fits_sha256"] = digest(archive)
        save_json(metadata_path, metadata)
        prepared = load_prepared(self.prepared, "c4")
        result, paired = summarize_run(self.output, "c4", "heldout", prepared, None, "cpu")
        self.assertEqual(result["status"], "invalid")
        self.assertIn("held-out weighted SSE cannot be reconstructed", result["anomaly"])
        self.assertIsNone(paired)

    def test_detects_rehashed_altered_final_decisions(self):
        archive = self.output / "fits.npz"
        arrays = read_arrays(archive)
        arrays["final_class"][0] = 0
        save_npz(archive, arrays)
        metadata_path = self.output / "metadata.json"
        metadata = read_json(metadata_path)
        metadata["fits_sha256"] = digest(archive)
        save_json(metadata_path, metadata)
        prepared = load_prepared(self.prepared, "c4")
        result, _ = summarize_run(self.output, "c4", "heldout", prepared, None, "cpu")
        self.assertEqual(result["status"], "invalid")
        self.assertIn("final family decisions disagree", result["anomaly"])

    def test_requires_matching_backend(self):
        prepared = load_prepared(self.prepared, "c4")
        result, _ = summarize_run(self.output, "c4", "heldout", prepared, None, "trf")
        self.assertEqual(result["status"], "invalid")
        self.assertIn("backend differs", result["anomaly"])

    def test_rejects_unavailable_fitted_family(self):
        archive = self.output / "fits.npz"
        arrays = read_arrays(archive)
        arrays["g5_weighted_sse"][0] = np.nan
        save_npz(archive, arrays)
        metadata_path = self.output / "metadata.json"
        metadata = read_json(metadata_path)
        metadata["fits_sha256"] = digest(archive)
        save_json(metadata_path, metadata)
        prepared = load_prepared(self.prepared, "c4")
        result, _ = summarize_run(self.output, "c4", "heldout", prepared, None, "cpu")
        self.assertEqual(result["status"], "invalid")
        self.assertIn("unavailable 5G fits", result["anomaly"])

    def test_refined_summary_resolves_relative_baseline_and_verifies_trials(self):
        refined = self.study.parent / "refined"
        output = refined / "c4/cpu/heldout"
        metadata = refine(self.prepared, self.output, FROZEN_POLICY, output, scope="all")
        baseline_reference = self.reference / "fits/holdout-r1/c4/cpu"
        refined_reference = self.reference / "fits/holdout-r2/c4/cpu"
        copytree(self.output, baseline_reference)
        refine(self.prepared, baseline_reference, FROZEN_POLICY, refined_reference, scope="all")
        self.assertFalse(Path(metadata["baseline"]).is_absolute())
        summary = summarize(refined, self.reference, refined=True)
        cohort = summary["cameras"]["c4"]["heldout"]
        record = cohort["runs"]["cpu"]
        self.assertEqual(summary["round"], 2)
        self.assertEqual(record["status"], "verified")
        self.assertEqual(cohort["references"]["cpu"]["status"], "verified")
        self.assertEqual(record["refinement"]["candidate_count"], 2)
        self.assertEqual(record["refinement"]["families"]["3"]["strategies"]["residual"]["scanned"], 2)
        paired = record["refinement"]["comparison_to_baseline"]["scores"]["heldout_weighted_sse"]["selected"]
        self.assertEqual(paired["matched_finite"], 2)

        archive = output / "trials.npz"
        arrays = read_arrays(archive)
        arrays["g3_residual_scan_trigger_flags"][0] ^= 1
        save_npz(archive, arrays)
        metadata["trials_sha256"] = digest(archive)
        save_json(output / "metadata.json", metadata)
        result = summarize(refined, self.reference, refined=True)["cameras"]["c4"]["heldout"]["runs"]["cpu"]
        self.assertEqual(result["status"], "invalid")
        self.assertIn("scan flags disagree", result["anomaly"])

        metadata["refinement_policy_sha256"] = "0" * 64
        save_json(output / "metadata.json", metadata)
        result = summarize(refined, self.reference, refined=True)["cameras"]["c4"]["heldout"]["runs"]["cpu"]
        self.assertEqual(result["status"], "invalid")
        self.assertIn("differs from the frozen policy", result["anomaly"])

    def test_paired_score_totals_only_use_common_finite_rows(self):
        result = score_comparison(np.array([9.0, 11.0, np.nan, 900.0]), np.array([10.0, 10.0, 15.0, np.nan]))
        self.assertEqual(result["matched_finite"], 2)
        self.assertEqual(result["current_only"], 1)
        self.assertEqual(result["reference_only"], 1)
        self.assertEqual(result["current_sum"], 20.0)
        self.assertEqual(result["reference_sum"], 20.0)
        self.assertEqual(result["wins_at_one_percent"], 1)
        self.assertEqual(result["losses_at_one_percent"], 1)


if __name__ == "__main__":
    unittest.main()
