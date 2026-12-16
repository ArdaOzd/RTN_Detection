"""Tiny acquisitions in an isolated synthetic allocation."""

from functools import partial
import io
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from codes.modular import archive_cache, pipeline, worker_pool
from codes.modular.analyzer import RTNAnalyzer
from codes.modular.cluster import Config, allocation
from codes.modular.compare_data import digest, prepare, read_json
from codes.modular.main import build_analyzer
from codes.modular.run_logger import RunLogger
from rtn.processing import read, uuid7, validate_row
from rtn.runtime import NATIVE_LIMITS
from rtn.tracking import by_id


_REVISION = dict(commit="a" * 40, source_dirty=False)


def _fit_fixture(barrier, channel, method, cpus):
    # Spawn imports the checkout afresh. Replace only the repository check,
    # leaving the real fit, screen, resource measurement and tracking in place.
    original = RTNAnalyzer.run_prepared
    scopes = []

    def run(analyzer, prepared, output):
        if not scopes and barrier:
            barrier.wait()
        if allocation() != cpus:
            raise AssertionError("Incorrect CPU share")
        result = original(analyzer, prepared, output)
        pool = worker_pool._state.scope.pool
        if cpus > 1 and pool is None:
            raise AssertionError("Expected warm fit workers")
        state = (analyzer, archive_cache._cache.get(), pool)
        if not scopes:
            scopes.extend(state)
        elif any(a is not b for a, b in zip(scopes, state)):
            raise AssertionError("Recreated analyzer, cache or worker pool")
        return result

    with (patch("rtn.tracking.revision", return_value=_REVISION),
          patch.object(RTNAnalyzer, "run_prepared", run)):
        pipeline._fit(channel, method, cpus)


def _screen_fixture(barrier, item):
    from codes.modular import mapped_screening

    original = mapped_screening.measure

    def measure(*args, **kwargs):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or kwargs["workers"] != 1:
            raise AssertionError("Expected CPU-only screening")
        if any(os.environ.get(key) != "1" for key in NATIVE_LIMITS):
            raise AssertionError("Native CPU cap missing")
        if barrier:
            barrier.wait()
        return original(*args, **kwargs)

    with (patch("rtn.tracking.revision", return_value=_REVISION),
          patch.object(mapped_screening, "measure", measure)):
        pipeline._screen(item)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = self.root / "settings"
        self.config.write_text(f"SCHEDULER=pbs\nDATA_ROOT={str(self.root)!r}\nRESULTS_ROOT={str(self.root)!r}\n")
        self.env = dict(PBS_JOBID="1", PBS_NCPUS="2", CUDA_VISIBLE_DEVICES="0",
                        RTN_EXPERIMENT_ID=uuid7(), RTN_JOB_ID=uuid7(),
                        RTN_SUBMITTED_COMMIT=_REVISION["commit"], RTN_CONFIG=str(self.config))
        values = np.random.default_rng(42).normal(200, 3, (150, 1, 2)).round()
        values[::3] += 30
        self.raw = self.root / "private.npy"
        np.save(self.raw, values)
        self.prepared = self.root / "prepared"
        prepare(self.raw, "c4", self.prepared, allow_nonpaper=True, record_paths=False)
        self.base = ["sequence", "--method", "cpu", "--prepared", "prepared"]

    def run_sequence(self, *args, barrier=None):
        with (patch.dict(os.environ, self.env, clear=True),
              patch("rtn.tracking.revision", return_value=_REVISION),
              patch.object(pipeline, "_fit", partial(_fit_fixture, barrier)),
              patch.object(pipeline, "_screen", partial(_screen_fixture, barrier))):
            return pipeline.main([*self.base, *args])

    def supervisor(self, report, status):
        root = self.root / self.base[0]
        row, = read(root / "processing.jsonl")
        validate_row(row)
        self.assertEqual((row["kind"], row["stage"], row["status"]), ("run", "pipeline", status))
        for key in ("run_id", "job_id", "experiment_id", "method", "commit", "source_dirty"):
            self.assertEqual(row[key], report[key])
        self.assertGreaterEqual(row["elapsed_s"], report.get("elapsed_s", 0))
        self.assertGreaterEqual(row["cpu_s"], 0)
        self.assertNotIn("reserved_s", row)
        index = by_id(Config.load(self.config), row["run_id"])
        self.assertTrue((index / "pipeline").samefile(root / "pipeline.json"))
        self.assertEqual(read(index / "receipt"), [row])
        return row

    def test_pinned_analyzer_checks_actual_revision_before_fitting(self):
        out = self.root / "cold"
        self.env["RTN_SUBMITTED_COMMIT"] = "b" * 40
        with (patch.dict(os.environ, self.env, clear=True),
              patch("rtn.tracking.revision", return_value=_REVISION),
              self.assertRaisesRegex(RuntimeError, "checkout")):
            build_analyzer("cpu").run_prepared(self.prepared, out)
        row, = read(out / "processing.jsonl")
        self.assertEqual((row["status"], row["end_reason"]), ("failed", "source-drift"))
        self.assertEqual(read_json(out / "run.json")["stages"], {})
        self.assertFalse((out / "initial").exists())

    def test_device_trace_covers_idle_intervals_and_closes_on_failure(self):
        self.base[2] = "trf"
        self.env["PBS_NGPUS"] = "1"
        samples = self.root / "sequence/gpu.csv"

        def interrupted(*args):
            samples.write_text("GPU, 560, 0, 0, 50, 1000, 25\nGPU, 560, 100, 8, 200, 1000, 100\n")
            raise RuntimeError("interrupted")

        with patch.object(pipeline, "monitor_gpu") as monitor, patch.object(pipeline, "_schedule", interrupted):
            monitor.return_value.poll.return_value = None
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_sequence()
            monitor.assert_called_once_with(samples, verified_scheduler="pbs")
            monitor.return_value.terminate.assert_called_once()
            monitor.return_value.wait.assert_called_once()
        report = read_json(self.root / "sequence/pipeline.json")
        row = self.supervisor(report, "failed")
        self.assertEqual(report["gpu"]["mean_pct"], 50)
        self.assertEqual(report["gpu"]["sample_ms"], 250)
        self.assertEqual((row["gpus_used"], row["gpu_avg_pct"], row["gpu_peak_pct"]), (1, 50, 100))
        self.assertEqual((row["gpu_sample_ms"], row["peak_vram_mib"], row["vram_mib"]), (250, 200, 1000))
        self.assertTrue((by_id(Config.load(self.config), row["run_id"]) / "gpu").samefile(samples))

    def test_empty_or_shortened_trace_cannot_complete_a_pipeline(self):
        self.base[2] = "trf"
        self.env["PBS_NGPUS"] = "1"
        for case, status, data in (("empty", None, ""), ("early", 0, "GPU, 560, 60, 8, 200, 1000, 100\n")):
            self.base[0] = case
            with (self.subTest(case=case), patch.object(pipeline, "monitor_gpu") as monitor,
                  patch.object(pipeline, "_schedule") as schedule):
                monitor.return_value.poll.return_value = status
                schedule.side_effect = lambda *args: (self.root / case / "gpu.csv").write_text(data)
                with self.assertRaises((RuntimeError, ValueError)):
                    self.run_sequence()
                report = read_json(self.root / case / "pipeline.json")
                row = self.supervisor(report, "failed")
                self.assertEqual(report["gpu_trace_status"], "incomplete")
                self.assertEqual(row["end_reason"], "gpu-trace-failed")
                self.assertNotIn("gpu_avg_pct", row)

    def test_granted_slots_are_not_recapped_at_the_submission_default(self):
        with patch.object(pipeline, "allocation", return_value=8), \
                patch.object(pipeline, "_schedule") as schedule, patch.object(pipeline, "_phases"):
            report = self.run_sequence("--mapped", "c4", self.raw.name)
        self.assertEqual((report["fit_cpus"], report["screen_cpus"]), (7, 1))
        self.assertEqual(schedule.call_args.args[-1], 7)

    def test_overlap_same_archives_and_linked_disjoint_receipts(self):
        # A serial implementation would deadlock at this barrier and time out.
        barrier = multiprocessing.get_context("spawn").Barrier(2, timeout=30)
        report = self.run_sequence("--mapped", "c4", self.raw.name, "--prepared", "prepared", barrier=barrier)
        root = self.root / "sequence"
        self.assertEqual(read_json(root / "pipeline.json"), report)
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertNotIn(self.raw.name, json.dumps(report))
        self.assertEqual((report["status"], report["fit_cpus"], report["screen_cpus"]), ("complete", 1, 1))
        self.assertGreater(report["elapsed_s"], 0)
        first, second, third = report["acquisitions"]
        self.assertNotIn("screen", first)
        self.assertNotIn("screen", third)
        screen = second["screen"]
        self.assertEqual((screen["workers"], screen["gpus_used"], screen["images_read"]), (1, 0, 0))
        self.assertGreater(screen["prepare_s"], 0)
        supervisor = self.supervisor(report, "completed")
        self.assertEqual(supervisor["gpus_used"], 0)
        self.assertIn("Inclusive process tree", supervisor["note"])
        rows = [supervisor, first["fit"], screen, second["fit"], third["fit"]]
        self.assertEqual(len({row["run_id"] for row in rows}), 5)
        config = Config.load(self.config)
        for row in rows:
            self.assertEqual(row["job_id"], self.env["RTN_JOB_ID"])
            self.assertEqual(row["experiment_id"], self.env["RTN_EXPERIMENT_ID"])
            self.assertEqual(row["commit"], _REVISION["commit"])
            self.assertTrue((by_id(config, row["run_id"]) / "pipeline").samefile(root / "pipeline.json"))
        local = self.root / "local"
        local.write_text("SCHEDULER=local\n")
        with patch.dict(os.environ, {"RTN_CONFIG": str(local)}, clear=True):
            reference = build_analyzer("cpu").run_prepared(self.prepared, self.root / "reference")
        prepared = root / "0001/screen/prepared"
        for filename in ("hist.npz", "all_hist.npz", "screen.npz"):
            self.assertEqual(digest(prepared / filename), digest(self.prepared / filename))
        for index, source in enumerate((self.prepared, prepared, self.prepared)):
            recorded = RunLogger.verify(root / f"{index:04d}/fit", prepared=source)
            self.assertEqual(recorded["run_id"], report["acquisitions"][index]["fit"]["run_id"])
            self.assertIn("refined/trials.npz", recorded["artifacts"])
            for name, sha in recorded["artifacts"].items():
                if name.endswith(".npz"):
                    self.assertEqual(sha, digest(reference.output / name))

    def test_prepared_only_keeps_full_budget_and_never_rescreens(self):
        report = self.run_sequence("--prepared", "prepared")
        self.assertEqual((report["fit_cpus"], report["screen_cpus"]), (2, 0))
        self.assertEqual(len(report["acquisitions"]), 2)
        self.assertFalse(any("screen" in block for block in report["acquisitions"]))
        with self.assertRaises(FileExistsError):
            self.run_sequence()

    def test_failed_screen_keeps_current_fit_and_stops_before_next(self):
        self.raw.write_bytes(b"invalid")
        with self.assertRaisesRegex(RuntimeError, "stage failed"):
            self.run_sequence("--mapped", "c4", self.raw.name, "--prepared", "prepared")
        report = read_json(self.root / "sequence/pipeline.json")
        first, second, third = report["acquisitions"]
        self.assertEqual(report["status"], "failed")
        self.supervisor(report, "failed")
        self.assertEqual(first["fit"]["status"], "completed")
        self.assertEqual(second["screen"]["status"], "failed")
        self.assertNotIn("fit", second)
        self.assertNotIn("fit", third)

    def test_failed_fit_propagates_and_preserves_receipt(self):
        (self.prepared / "metadata.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "stage failed"):
            self.run_sequence("--prepared", "prepared")
        report = read_json(self.root / "sequence/pipeline.json")
        self.assertEqual(report["status"], "failed")
        self.supervisor(report, "failed")
        self.assertEqual(report["acquisitions"][0]["fit"]["status"], "failed")
        self.assertNotIn("fit", report["acquisitions"][1])

    def test_bad_order_and_paths_fail_before_writing(self):
        with patch("sys.stderr", new_callable=io.StringIO) as log:
            with self.assertRaises(SystemExit):
                pipeline.main(["sequence", "--mapped", "c4", self.raw.name])
            self.assertNotIn(self.raw.name, log.getvalue())
        self.base[0] = "../other"
        with self.assertRaisesRegex(ValueError, "RESULTS_ROOT"):
            self.run_sequence()
        self.assertFalse((self.root / "sequence").exists())

    def test_insufficient_cpu_grant_and_source_drift_leave_prelaunch_receipts(self):
        self.env["PBS_NCPUS"] = "1"
        with patch.object(pipeline, "_schedule") as schedule:
            with self.assertRaisesRegex(ValueError, "two allocated CPUs"):
                self.run_sequence("--mapped", "c4", self.raw.name)
            self.supervisor(read_json(self.root / "sequence/pipeline.json"), "failed")
            self.base[0] = "drift"
            self.env["RTN_SUBMITTED_COMMIT"] = "b" * 40
            with self.assertRaisesRegex(RuntimeError, "checkout"):
                self.run_sequence()
            report = read_json(self.root / "drift/pipeline.json")
            self.assertEqual(report["status"], "failed")
            self.assertEqual(self.supervisor(report, "failed")["end_reason"], "source-drift")
            schedule.assert_not_called()
