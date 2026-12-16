"""Use real six-pixel numerical output with synthetic scheduler receipts."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from codes.modular.analyzer import RTNAnalyzer
from codes.modular.compare_data import digest, prepare, read_json, save_json
from codes.modular.cpu_fit import CPUTrustRegion
from codes.modular.run_logger import RunLogger
from rtn.processing import public_ids, read, uuid7, write
from rtn.tracking import by_id
from scripts import verify_fel_optimization as gate


class FELVerificationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.roots = [self.base / name for name in gate.ARMS]
        self.reference = self.base / "reference"
        self.history = self.base / "history"

    def fixture(self, *, unavailable=False):
        self.enterContext(patch.object(gate, "BLOCKS", {"c4": (200, 0, 6)}))
        self.enterContext(patch.object(gate, "METHODS", ("cpu",)))
        self.enterContext(patch("scripts.compare_fel_blocks.BLOCK_SHAPE", (2, 3)))
        self.enterContext(patch.dict("scripts.compare_fel_blocks.PAPER_TILES", {"c4": (200, (0, 0))}))

        inputs = self.reference / "inputs/c4"
        inputs.mkdir(parents=True)
        raw, manifest, tile = (inputs / name for name in ("raw.npy", "frames.jsonl", "tile.json"))
        stack = np.random.default_rng(42).normal(200, 4, (200, 2, 3)).round()
        stack[::3] += 30
        if unavailable:
            stack[:, 0, 0] = 100
        np.save(raw, stack)
        manifest.write_text("".join(json.dumps(dict(index=i, name=f"{i}.fits", bytes=1)) + "\n" for i in range(200)))
        save_json(tile, dict(sensor="c4", shape_fyx=list(stack.shape), dtype=stack.dtype.str, active_origin_yx=[0, 0],
                             raw_npy_sha256=digest(raw), frames_sha256=digest(manifest)))
        prepared = self.reference / "prepared/c4"
        prepare(raw, "c4", prepared, frame_manifest=manifest, source_metadata=tile, force_all=True, allow_nonpaper=True)
        first, second = [root / "c4/cpu" for root in self.roots]
        with redirect_stdout(StringIO()):
            analyzer = RTNAnalyzer(fitter=CPUTrustRegion(max_nfev=12), logger=RunLogger(progress=False))
            analyzer.run_prepared(prepared, first)
        shutil.copytree(first, second)
        for directory in (first, second):
            row, = read(directory / "processing.jsonl")
            row.update(site="fel", scheduler="pbs", run_id=uuid7(), job_id=uuid7(),
                       commit=("a" if directory == first else "b") * 40,
                       source_dirty=False, exit_code=0)
            write(directory / "processing.jsonl", [row])
            record = read_json(directory / "run.json")
            record.update(public_ids(row), revision={"commit": row["commit"], "source_changes": False})
            save_json(directory / "run.json", record)
            save_json(directory.with_suffix(".timing.json"), dict(public_ids(row), cpus=1, exit_code=0,
                      seconds=row["elapsed_s"], cpu_seconds=row["cpu_s"]))
        self.historical(record)
        return second

    def historical(self, record):
        name = "c4/cpu/run.json"
        path = self.history / name
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(path, record)
        (self.history / "checksums.sha256").write_text(f"{digest(path)}  {name}\n")

    def check(self, passed=False):
        report = gate.verify(*self.roots, self.reference, history=self.history)
        self.assertNotIn(str(self.base), json.dumps(report))
        self.assertEqual(report["passed"], passed, report)
        return report, report["cameras"]["c4"]["methods"]["cpu"]

    def test_exact_pair_and_independent_historical_check(self):
        directory = self.fixture()
        report, pair = self.check(True)
        self.assertEqual(report["exact_archives"], 3)
        self.assertEqual(report["historical_matches"], {"before": 3, "after": 3})
        self.assertEqual(pair["refined"]["changed"], {"initial": 0, "bic": 0, "final": 0})
        self.assertEqual(pair["initial"]["candidates"], 6)
        self.assertEqual(pair["before"]["trials"], pair["after"]["trials"])
        self.assertNotEqual(pair["before"]["run_id"], pair["after"]["run_id"])
        old = read_json(directory / "run.json")
        old["artifacts"]["refined/trials.npz"] = "0" * 64
        self.historical(old)
        report, pair = self.check()
        self.assertEqual(report["exact_archives"], 3)
        self.assertEqual(report["verified_pairs"], 0)
        self.assertEqual(report["historical_matches"], {"before": 2, "after": 2})
        self.assertCountEqual(pair["errors"], ["before_trials_historical", "after_trials_historical"])
        old = read_json(directory / "run.json")
        old["input"]["ordered_frame_manifest_sha256"] = "0" * 64
        self.historical(old)
        self.check()

    def test_drift_counted_despite_stale_receipt(self):
        directory = self.fixture()
        for stage, key in (("initial/fits.npz", "final_class"), ("refined/fits.npz", "g3_weighted_sse"),
                           ("refined/trials.npz", "g3_residual_scan_seed_weighted_sse")):
            path = directory / stage
            with np.load(path, allow_pickle=False) as archive:
                data = dict(archive)
            data[key].flat[0] += 1
            np.savez(path, **data)
        report, pair = self.check()
        self.assertEqual(report["exact_archives"], 0)
        self.assertEqual(report["historical_matches"], {"before": 3, "after": 0})
        for phase, archive in pair["archives"].items():
            self.assertIn(f"after_{phase}_historical", pair["errors"])
            self.assertNotIn(f"before_{phase}_historical", pair["errors"])
            change, = archive["drift"]
            self.assertEqual(change["mismatches"], 1)

    def test_unavailable_fits_fail_even_with_identical_bytes(self):
        self.fixture(unavailable=True)
        report, pair = self.check()
        self.assertEqual(report["exact_archives"], 3)
        self.assertIn("before_unavailable", pair["errors"])
        self.assertGreater(pair["refined"]["unclassified"], 0)

    def test_changed_policy_with_identical_archives_fails(self):
        directory = self.fixture()
        record = read_json(directory / "run.json")
        record["recipe"]["selection"]["seed"] += 1
        save_json(directory / "run.json", record)
        report, pair = self.check()
        self.assertEqual(report["exact_archives"], 3)
        self.assertIn("after_invalid", pair["errors"])
        self.assertIn("resources", pair["after"])

    def test_environment_changed_despite_identical_archives(self):
        directory = self.fixture()
        record = read_json(directory / "run.json")
        record["versions"]["numpy"] = "different"
        save_json(directory / "run.json", record)
        report, pair = self.check()
        self.assertEqual(report["exact_archives"], 3)
        self.assertEqual(report["historical_matches"], {"before": 3, "after": 3})
        self.assertEqual(pair["errors"], ["environment_versions"])

    def test_gpu_timing_matches_sibling_samples(self):
        directory = self.fixture()
        row, = read(directory / "processing.jsonl")
        row.update(method="trf", gpu_model="GPU", gpu_avg_pct=50.0, gpu_peak_pct=80.0, peak_vram_mib=150.0)
        write(directory / "processing.jsonl", [row])
        samples = directory.with_suffix(".gpu.csv")
        samples.write_text("GPU, 560, 20, 2, 100, 8000, 40\nGPU, 560, 80, 14, 150, 8000, 100\n")
        timing = directory.with_suffix(".timing.json")
        save_json(timing, dict(read_json(timing), gpu=gate.gpu_summary(samples)))
        args = (directory, read_json(directory / "run.json"), "c4", "trf")
        self.assertEqual(gate._measurements(*args)["resources"]["gpu_samples"], 2)
        samples.write_text("GPU, 560, 80, 14, 150, 8000, 100\n")
        with self.assertRaises(ValueError):
            gate._measurements(*args)

    def test_missing_run_duplicate_ids_and_wrong_order_fail(self):
        self.fixture()
        with patch.object(gate, "METHODS", ("cpu", "trf")):
            report, _ = self.check()
            self.assertEqual(report["verified_pairs"], 1)
            self.assertEqual(report["expected_archives"], 6)
        report = gate.verify(self.roots[0], self.roots[0], self.reference, history=self.history)
        self.assertFalse(report["passed"])
        self.assertIn("run_identity", report["errors"])
        self.assertIn("execution_revision", report["errors"])
        reversed_revisions = gate.verify(*self.roots, self.reference, history=self.history,
                                         commits=["b" * 40, "a" * 40])
        self.assertIn("execution_revision", reversed_revisions["errors"])
        manifest = self.reference / "inputs/c4/frames.jsonl"
        manifest.write_text("".join(reversed(manifest.read_text().splitlines(keepends=True))))
        self.assertIn("c4_reference", self.check()[0]["errors"])

    def test_tracked_cli_links_both_success_and_failure(self):
        directory = self.fixture()
        config = gate.Config(None, {"RESULTS_ROOT": str(self.base / "tracking"), "SCHEDULER": "pbs"})
        self.enterContext(patch.object(gate, "HISTORY", self.history))
        self.enterContext(patch.object(gate.Config, "load", return_value=config))
        self.enterContext(patch("codes.modular.cluster.active_scheduler", return_value="pbs"))
        self.enterContext(patch.object(gate, "allocation", return_value=1))
        self.enterContext(patch("rtn.tracking.allocation_ids", return_value={
            "experiment_id": read_json(directory / "run.json")["experiment_id"], "job_id": uuid7(),
        }))
        self.enterContext(patch("rtn.tracking.revision", return_value={"commit": "b" * 40, "source_dirty": False}))
        self.enterContext(patch.dict("os.environ", RTN_SUBMITTED_COMMIT="b" * 40))
        terminal = StringIO()
        for expected in ("completed", "failed"):
            output = config.path("RESULTS_ROOT") / (expected + ".json")
            args = list(map(str, (*self.roots, "--reference", self.reference, "--output", output)))
            args.extend(["--commits", "a" * 40, "b" * 40])
            with redirect_stdout(terminal), redirect_stderr(terminal):
                if expected == "completed":
                    outside = args.copy()
                    outside[outside.index("--output") + 1] = str(self.base / "outside.json")
                    with self.assertRaisesRegex(ValueError, "RESULTS_ROOT"):
                        gate.main(outside)
                    with patch.dict("os.environ", RTN_SUBMITTED_COMMIT="c" * 40), self.assertRaisesRegex(
                            RuntimeError, "checkout"):
                        gate.main(args)
                    self.assertFalse(output.exists())
                if expected == "failed":
                    directory.with_suffix(".timing.json").write_text("{}")
                    with self.assertRaises(ValueError):
                        gate.main(args)
                else:
                    gate.main(args)
            report = read_json(output)
            folder = by_id(config, report["run_id"])
            receipt, = read(folder / "receipt")
            self.assertEqual(receipt["status"], expected)
            self.assertEqual(public_ids(report), public_ids(receipt))
            self.assertEqual((folder / "comparison").resolve(), output.resolve())
            self.assertEqual(report["passed"], expected == "completed")
        self.assertNotIn(str(self.base), terminal.getvalue())

    def test_archived_matrix_has_all_historical_receipts(self):
        self.assertEqual(len(gate.ARCHIVES) * len(gate.BLOCKS) * len(gate.METHODS), 36)
        for camera in gate.BLOCKS:
            for method in gate.METHODS:
                receipt = gate._historical(gate.HISTORY, camera, method)
                self.assertEqual(receipt["artifacts"]["policy.json"], digest(gate.FROZEN_POLICY))
