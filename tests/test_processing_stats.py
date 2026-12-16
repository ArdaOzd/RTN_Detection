"""Exercise the public ledger and private accounting bridge with tiny fixtures."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID

from codes.modular.cluster import Config
from rtn import processing as ledger
from rtn.tracking import by_id, collect, link, register, require_submitted_revision, spool, track
from scripts.processing_stats import comparable, update


class ProcessingTests(unittest.TestCase):
    def test_submission_check_records_failed_attempts(self):
        sha = "a" * 40
        clean = dict(commit=sha, source_dirty=False)
        for submitted, actual in (("", clean), ("b" * 40, clean), (sha, {}), (sha, dict(clean, source_dirty=True))):
            with (patch.dict(os.environ, RTN_SUBMITTED_COMMIT=submitted),
                  patch("rtn.tracking.revision", return_value=actual),
                  self.assertRaisesRegex(RuntimeError, "checkout"),
                  track("verify", "Check execution revision.", config=self.config) as row):
                require_submitted_revision(row)
            saved, = ledger.read(by_id(self.config, row["run_id"]) / "receipt")
            self.assertEqual((saved["status"], saved["end_reason"]), ("failed", "source-drift"))
        with patch.dict(os.environ, RTN_SUBMITTED_COMMIT=sha):
            require_submitted_revision(clean)

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.path = self.root / "processing.jsonl"
        self.config = Config(self.root / ".config", dict(SCHEDULER="pbs", RESULTS_ROOT=str(self.root)))
        self.env = patch.dict(os.environ, {"PBS_JOBID": "234", "RTN_EXPERIMENT_ID": ledger.uuid7()}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_ids_across_sites_and_duplicate_protection(self):
        with patch("time.time_ns", return_value=1700000000000000000):
            ids = {ledger.uuid7() for _ in range(512)}
        self.assertEqual(len(ids), 512)
        for value in ids:
            self.assertEqual(UUID(value).version, 7)
            self.assertEqual(UUID(value).int >> 80, 1700000000000)
        first = register(self.config, "234", "screen", "First pilot.")
        second = dict(first, run_id=ledger.uuid7(), site="phoebe", scheduler="slurm")
        rows = update(self.path, [first, second])
        self.assertEqual(next(r for r in rows if r["kind"] == "experiment")["site"], "multiple")
        self.assertEqual(ledger.read(self.path), rows)
        self.assertEqual(len(self.path.read_text().splitlines()), 3)
        self.assertEqual(update(self.path, [first]), rows)
        with self.assertRaises(ValueError):
            ledger.validate(rows + [first])
        with self.assertRaises(ValueError):
            update(self.path, [dict(first, experiment_id=ledger.uuid7())])
        self.assertEqual(ledger.read(self.path), rows)

    def test_shared_pbs_job_caches_terminal_accounting_and_keeps_retries(self):
        job = register(self.config, "234", "fit", "Include both cameras.")
        with track("fit", "First attempt.", config=self.config, camera="c4", pixels=6) as first:
            pass
        with self.assertRaises(RuntimeError):
            with track("fit", "Failed replay.", config=self.config, previous=first) as child:
                raise RuntimeError("Deliberately private diagnostic")
        self.assertNotEqual(first["run_id"], child["run_id"])
        self.assertEqual(child["replay_of"], first["run_id"])
        self.assertEqual(first["job_id"], job["run_id"])
        self.assertTrue((by_id(self.config, job["run_id"]) / first["run_id"] / "receipt").is_file())
        self.assertTrue((by_id(self.config, first["experiment_id"]) / first["run_id"]).is_dir())
        self.assertEqual(first["commit"], ledger.revision()["commit"])
        link(self.config, first["run_id"], "report", self.path)
        with self.assertRaises(ValueError):
            link(self.config, first["run_id"], "report", self.root)
        self.assertEqual(len(list(spool(self.config).glob("*.job"))), 1)
        with patch("rtn.tracking.read_job", return_value=dict(
                status="failed", end_reason="nonzero-exit", reserved_s=90, elapsed_s=9, cpus=2, gpus=0)) as read:
            batch = collect(self.config)
            self.assertEqual(batch, collect(self.config))
            read.assert_called_once()
        new = update(self.path, batch)
        self.assertEqual(len(new), 4)
        self.assertEqual(sum(r.get("reserved_s", 0) for r in new), 90)
        self.assertNotIn("Deliberately", self.path.read_text())
        self.assertNotIn("number", self.path.read_text())
        self.assertEqual(ledger.merge(new, [job]), new)
        with self.assertRaises(ValueError):
            ledger.merge(new, [dict(first, elapsed_s=999)])
        self.assertEqual(ledger.merge(new, batch), new)
        annotated = [dict(row, note="Reviewed receipt.") for row in new]
        self.assertEqual(ledger.merge(annotated, batch), annotated)
        self.assertEqual(next(r for r in new if r["kind"] == "job")["commit"], first["commit"])
        self.assertTrue((by_id(self.config, first["run_id"]) / "report").is_file())

    def test_interrupted_array_and_same_number_on_another_scheduler(self):
        config = Config(self.config.file, {**self.config.values, "SCHEDULER": "slurm"})
        with patch.dict(os.environ, {"SLURM_ARRAY_JOB_ID": "23", "SLURM_ARRAY_TASK_ID": "4",
                                     "SLURM_JOB_ID": "27"}, clear=True):
            with track("fit", "First attempt.", config=config) as row:
                snapshot = dict(row)
        ledger.write(spool(config) / (row["run_id"] + ".run"), [snapshot])
        with patch("rtn.tracking.read_job", return_value=dict(
                status="timeout", end_reason="walltime-limit", reserved_s=30, elapsed_s=30)) as read:
            job, child = collect(config)
            read.assert_called_once_with("slurm", "23_4", bin_dir=None)
        self.assertEqual(job["status"], child["status"])
        self.assertNotIn("elapsed_s", child)
        stats, = comparable([job, child], "phoebe", "fit", "job")
        self.assertEqual(stats["n"], 0)
        self.assertEqual(stats["timeout_lower_bounds_s"], [30])

    def test_estimates_exclude_failures_and_split_profiles(self):
        included = dict(kind="run", stage="fit", method="cpu", site="fel", cpus=2, status="completed")
        rows = [dict(included, elapsed_s=n) for n in (10, 20)]
        rows += [dict(included, elapsed_s=1, status="failed"), dict(included, cpus=4, elapsed_s=7)]
        first, second = comparable(rows, "fel", "fit", "run")
        self.assertEqual((first["n"], first["median_s"], second["max_s"]), (2, 15, 7))
        self.assertEqual(first["statuses"]["failed"], 1)

    def test_only_latest_five_to_ten_lines_are_parsed_for_estimates(self):
        examples = ledger.read()[-10:]
        ledger.write(self.path, examples)
        self.path.write_bytes(b"earlier invalid data\n" + self.path.read_bytes())
        self.assertEqual(ledger.recent(path=self.path), examples)
        self.assertEqual(ledger.recent(5, self.path), examples[-5:])
        for count in (4, 11):
            with self.assertRaises(ValueError):
                ledger.recent(count, self.path)

    def test_validation_rejects_bad_public_data_and_missing_parents(self):
        with self.assertRaises(ValueError):
            ledger.parse('{"cpus":1,"cpus":2}')
        job = register(self.config, "234", "screen", "First pilot.")
        for fields in ({"number": "234"}, {"note": "Local /tmp/run"}, {"note": "user@example.test"},
                       {"note": "Check node.example"}, {"pixels": -5}, {"frames": 2.2}, {"cpus": True},
                       {"gpu_avg_pct": 101}, {"cpu_s": float("nan")}, {"experiment_id": "invalid"},
                       {"evidence": "results/../other.json"}, {"kind": "run", "job_id": ledger.uuid7()}):
            with self.subTest(field=next(iter(fields))), self.assertRaises(ValueError):
                ledger.merge([], [dict(job, **fields)])

    def test_tracked_evidence_and_backfill_do_not_depend_on_private_inputs(self):
        from scripts.import_processing_history import history
        rows = ledger.read()
        ledger.validate(rows)
        with patch("scripts.import_processing_history._archived_bytes", return_value=None):
            self.assertEqual(ledger.backfill(rows, history()), rows)
        self.assertTrue(all(r["pixels"] == 216 for r in rows if r.get("cohort") == "controls"))
        self.assertTrue(all((ledger.LEDGER.parents[1] / r["evidence"]).is_file()
                            for r in rows if r.get("evidence")))
        self.assertEqual(len(set(ledger.identity(r) for r in rows)), len(rows))
