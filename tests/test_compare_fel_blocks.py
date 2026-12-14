"""Exercise the FEL summary against a small real analyzer run and partial results."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from codes.modular.analyzer import RTNAnalyzer
from codes.modular.compare_data import prepare, read_json, save_json
from codes.modular.cpu_fit import CPUTrustRegion
from codes.modular.run_logger import RunLogger
from scripts.compare_fel_blocks import compare_to_cpu, main, summarize


class CompareFELBlocksTests(unittest.TestCase):
    def test_real_archives_and_partial_results(self):
        with TemporaryDirectory() as temporary, patch("scripts.compare_fel_blocks.BLOCK_SHAPE", (2, 3)), (
            patch.dict("scripts.compare_fel_blocks.PAPER_TILES", {"c4": (200, (0, 0))})
        ):
            base = Path(temporary)
            raw, manifest = base / "frames.npy", base / "frames.txt"
            stack = np.random.default_rng(42).normal(200, 4, (200, 2, 3)).round()
            stack[::3] += 30
            stack[:, 0, 0] = 100
            np.save(raw, stack)
            manifest.write_text("frame\n" * 200)
            reference = base / "reference"
            prepared = reference / "prepared" / "c4"
            prepare(raw, "c4", prepared, frame_manifest=manifest, force_all=True, allow_nonpaper=True)
            root = base / "runs"
            cpu = root / "c4" / "cpu"
            RTNAnalyzer(fitter=CPUTrustRegion(max_nfev=12), logger=RunLogger(progress=False)).run_prepared(prepared, cpu)
            gpu = root / "c4" / "trf"
            gpu.mkdir()
            save_json(gpu / "run.json", {
                "status": "failed", "error_type": "RuntimeError", "private_path": str(base),
                "stages": {"fit": {"status": "failed", "seconds": 2}},
            })

            output = base / "output" / "comparison.json"
            main([str(root), "--reference", str(reference), "--output", str(output)])
            result = read_json(output)
            c4 = result["cameras"]["c4"]
            cpu_row = c4["runs"]["cpu"]
            self.assertEqual(cpu_row["status"], "verified", cpu_row.get("error"))
            self.assertEqual(cpu_row["run_id"], read_json(cpu / "run.json")["run_id"])
            self.assertEqual(c4["prepared"]["candidate_count"], 6)
            self.assertEqual(cpu_row["initial"]["candidate_count"], 6)
            self.assertEqual(cpu_row["initial"]["families"]["5"]["unavailable"], 1)
            self.assertEqual(cpu_row["refined"]["scores"]["weighted_sse"]["selected"]["count"], 5)
            refined = cpu_row["vs_cpu"]["refined"]["decisions"]["final"]
            self.assertEqual(refined["family_changes"], 0)
            self.assertEqual(refined["binary_compared"], 5)
            self.assertEqual(refined["unavailable_pairs"], 1)
            self.assertEqual(c4["runs"]["trf"]["error_type"], "RuntimeError")
            self.assertEqual(c4["runs"]["lm"]["status"], "missing")
            self.assertEqual(result["cameras"]["c5"]["prepared"]["status"], "missing")
            self.assertNotIn(str(base), json.dumps(result))

            run = read_json(cpu / "run.json")
            run["input"]["raw_sha256"] = "0" * 64
            save_json(cpu / "run.json", run)
            cpu_row = summarize(root, reference)["cameras"]["c4"]["runs"]["cpu"]
            self.assertEqual(cpu_row["error"], "run inputs differ from the frozen preparation")

    def test_binary_changes_exclude_unavailable_rows(self):
        baseline = ({"final": np.array([1, 3, 5, 0, 1])}, {}, np.array([0, 1, 0, 1, 0]))
        alternate = ({"final": np.array([3, 1, 3, 5, 0])}, {}, baseline[2])
        report = compare_to_cpu(alternate, baseline)["decisions"]["final"]
        self.assertEqual(report["family_changes"], 5)
        self.assertEqual(report["binary_changes"], 2)
        self.assertEqual(report["binary_compared"], 3)
        self.assertEqual(report["single_to_multi"], 1)
        self.assertEqual(report["multi_to_single"], 1)
        self.assertEqual(report["unavailable_pairs"], 2)
