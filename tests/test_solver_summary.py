"""Small regression checks for paired metrics and GPU telemetry."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from codes.modular.compare_data import digest, save_json, save_npz
from codes.modular.solver_summary import compare_full, measure, paired_interval, selected_errors


class SolverSummaryTests(unittest.TestCase):
    def test_paired_resampling_preserves_proportional_errors(self):
        coords = np.indices((16, 16)).reshape(2, -1).T * 16
        error = np.arange(1, len(coords) + 1, dtype=float)
        np.testing.assert_allclose(paired_interval(coords, error * 0.95, error), [-5, -5])
        with self.assertRaises(ValueError):
            paired_interval(coords, error * np.nan, error)

    def test_selection_and_model_vs_detection_changes(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            old, new = folder / "old", folder / "new"
            for path, labels in ((old, [1, 3, 5]), (new, [3, 5, 5])):
                path.mkdir()
                fields = dict(final_class=np.array(labels), coords=np.eye(3, 2), sensor_coords=np.eye(3, 2))
                for family in (1, 3, 5):
                    for key in ("heldout_weighted_sse", "weighted_sse", "nfev"):
                        fields[f"g{family}_{key}"] = np.full(3, family)
                    for key in ("converged", "covariance_valid"):
                        fields[f"g{family}_{key}"] = np.ones(3, dtype=bool)
                save_npz(path / "fits.npz", fields)
            np.testing.assert_array_equal(selected_errors(new)[1], [3, 5, 5])
            delta = compare_full(new, old)
            self.assertEqual((delta["label_changes"], delta["binary_changes"]), (2, 1))

    def test_process_cpu_fraction_and_gpu_samples(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            save_npz(folder / "fits.npz", {"example": np.zeros(2)})
            save_json(folder / "metadata.json", {"backend": "trf", "resources": {
                "cpu_affinity_count": 4, "process_tree_peak_pss_bytes": 2**20},
                "fits_sha256": digest(folder / "fits.npz")})
            save_json(folder / "process-time.json", {
                "wall_seconds": 10, "user_seconds": 18, "system_seconds": 2, "exit_code": 0})
            with self.assertRaises(ValueError):
                measure(folder)
            (folder / "nvidia-smi.csv").write_text(
                "name, utilization.gpu [%], memory.used [MiB]\nA100, 0, 0\nA100, 80, 532\n")
            result = measure(folder)
            self.assertEqual(result["cpu_pct"], 50)
            self.assertEqual(result["gpu_pct"], 40)
            self.assertEqual(result["gpu_peak_mib"], 532)
            telemetry = folder / "nvidia-smi.csv"
            telemetry.write_text(telemetry.read_text().replace("A100", "RTX 4090"))
            self.assertEqual(measure(folder)["gpu_pct"], 40)
            telemetry.write_text(telemetry.read_text().replace("RTX 4090", "A100", 1))
            with self.assertRaises(ValueError):
                measure(folder)
