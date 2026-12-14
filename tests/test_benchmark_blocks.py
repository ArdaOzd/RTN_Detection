"""Small fixtures for the scheduled block benchmark."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.benchmark_blocks import check_input, gpu_summary
from scripts.benchmark_screening import ordered_paths


class BenchmarkTests(unittest.TestCase):
    def test_require_exact_roi_and_prepared_data(self):
        with TemporaryDirectory() as work:
            folder = Path(work) / "prepared/c4"
            folder.mkdir(parents=True)
            data = dict(sensor="c4", shape=[999, 256, 256], origin=[0, 0],
                        candidate_count=14432, artifact_sha256={})
            for name in ("hist.npz", "screen.npz", "all_hist.npz"):
                (folder / name).write_bytes(b"fixture")
                data["artifact_sha256"][name] = hashlib.sha256(b"fixture").hexdigest()
            metadata = folder / "metadata.json"
            metadata.write_text(json.dumps(data))
            self.assertEqual(check_input(Path(work), "c4"), folder)
            (folder / "all_hist.npz").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "archive"):
                check_input(Path(work), "c4")
            metadata.write_text(json.dumps(dict(data, origin=[1, 0])))
            with self.assertRaisesRegex(ValueError, "block"):
                check_input(Path(work), "c4")

    def test_files_follow_original_order_and_cannot_escape_directory(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            manifest = folder / "frames.jsonl"
            for names in (["b.fits", "a.fits"], ["a.fits", "a.fits"], ["../other.fits", "a.fits"]):
                manifest.write_text("\n".join(json.dumps(dict(index=i, name=n)) for i, n in enumerate(names)))
                if names[0] == "b.fits":
                    self.assertEqual(ordered_paths(manifest, folder, 2), [folder / n for n in names])
                else:
                    with self.assertRaises(ValueError):
                        ordered_paths(manifest, folder, 2)

    def test_only_one_gpu_model_and_valid_samples(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "gpu.csv"
            path.write_text("GPU, 560, 0, 2, 100, 8000, 40\nGPU, 560, 80, 14, 400, 8000, 100\n")
            result = gpu_summary(path)
            self.assertEqual(result["mean_pct"], 40)
            self.assertEqual(result["peak_memory_mib"], 400)
            for value in ("", "GPU, 560, 110, 0, 0, 8000, 50\n", path.read_text().replace("GPU", "other", 1)):
                path.write_text(value)
                with self.assertRaises(ValueError):
                    gpu_summary(path)
