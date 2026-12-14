"""Check historical imports against compact tracked evidence only."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import import_processing_history as importer


class ProcessingHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(importer, "_archived_bytes", return_value=None):
            cls.rows = list(importer.history())
        cls.index = {row["key"]: row for row in cls.rows}

    def test_records_have_unique_keys_and_valid_parents(self):
        seen = {}
        for row in self.rows:
            self.assertRegex(row["key"], r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
            self.assertNotIn(row["key"], seen)
            self.assertTrue((importer.ROOT / row["evidence"]).is_file())
            if row["kind"] == "experiment":
                self.assertEqual(row["key"], row["experiment"])
            else:
                self.assertEqual(seen[row["experiment"]]["kind"], "experiment")
                self.assertEqual(seen[row["experiment"]]["site"], row["site"])
            if "job" in row:
                self.assertEqual(self.index[row["job"]]["kind"], "job")
                self.assertEqual(self.index[row["job"]]["experiment"], row["experiment"])
            seen[row["key"]] = row

    def test_fel_import_retains_failed_screening_and_measured_solver_times(self):
        rows = [row for row in self.rows if row["experiment"] == "fel-blocks-20261214"]
        self.assertEqual(sum(row["kind"] == "job" for row in rows), 10)
        self.assertEqual(sum(row["kind"] == "run" and row["stage"] == "fit-refine" for row in rows), 12)
        self.assertEqual(sum(row["kind"] == "run" and row["stage"] == "replay" for row in rows), 2)
        self.assertTrue(all(row["kind"] == "job" for row in rows if row["stage"] == "screen"))
        self.assertEqual(sum(row["elapsed_s"] for row in rows if row["kind"] == "job"), 876)
        failed = {row["camera"]: row for row in rows if row["status"] == "failed"}
        self.assertEqual(failed["c5"]["exit_code"], 1)
        self.assertEqual(failed["c5"]["images_read"], 10_000)
        self.assertAlmostEqual(failed["c5"]["input_s"], 302.46, places=2)
        c4_gpu = self.index["fel-blocks-20261214-c4-trf"]
        self.assertAlmostEqual(c4_gpu["elapsed_s"], 6.47517, places=4)
        self.assertEqual(c4_gpu["workers"], 3)
        self.assertEqual(c4_gpu["images_read"], 0)
        self.assertEqual(c4_gpu["gpu_sample_ms"], 250)

    def test_tracked_fallback_preserves_main_phoebe_runs_without_job_accounting(self):
        study = [row for row in self.rows if row["experiment"] == "phoebe-solver-study-20261212"]
        self.assertEqual(len(study), 25)
        self.assertFalse(any(row["kind"] == "job" for row in study))
        primary = self.index["phoebe-solver-study-20261212-study-c4-trf-full"]
        self.assertEqual(primary["elapsed_s"], 10.34)
        self.assertNotIn("reserved_s", primary)
        analyzer = [row for row in self.rows if row["experiment"] == "phoebe-analyzer-20261214"]
        self.assertEqual(sum(row["kind"] == "run" for row in analyzer), 16)
        self.assertEqual(sum(row["kind"] == "job" for row in analyzer), 4)
        self.assertNotIn("elapsed_s", self.index["phoebe-analyzer-20261214-job-trf-old-new-new2-old2"])
        batch = [row for row in self.rows if row["stage"] == "batch-sweep"]
        self.assertEqual(len(batch), 24)
        self.assertTrue(all(row["gpus_used"] == 1 and "gpus" not in row for row in batch))

    def test_optional_archive_checks_manifest_before_deserializing(self):
        with tempfile.TemporaryDirectory() as work, patch.object(importer, "ROOT", Path(work)):
            receipt = Path(work) / "results" / "process-time.json"
            receipt.parent.mkdir()
            expected = b'{"wall_seconds": 1}'
            descriptor = {"bytes": len(expected), "sha256": hashlib.sha256(expected).hexdigest()}
            self.assertIsNone(importer._archived_bytes("results", receipt.name, descriptor))
            receipt.write_bytes(expected)
            self.assertEqual(importer._archived_bytes("results", receipt.name, descriptor), expected)
            receipt.write_bytes(expected.replace(b"1", b"2"))
            with self.assertRaisesRegex(ValueError, "failed verification"):
                importer._archived_bytes("results", receipt.name, descriptor)
