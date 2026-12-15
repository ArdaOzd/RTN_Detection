"""Small real analyzer run with a synthetic Slurm receipt and a retained archive."""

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
from scripts import verify_phoebe_optimization as gate


def change(path, key, value):
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays[key].flat[0] = value(arrays[key].flat[0])
    np.savez(path, **arrays)


class PhoebeVerificationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.reference = self.base / "reference"
        self.frozen = self.reference / "prepared/c4"
        self.archive = self.base / "archive"
        self.directory = self.base / "pilot/cpu"
        self.enterContext(patch.object(gate, "BLOCKS", {"c4": (200, 0, 6)}))
        self.enterContext(patch("scripts.compare_fel_blocks.BLOCK_SHAPE", (2, 3)))
        self.enterContext(patch.dict("scripts.compare_fel_blocks.PAPER_TILES", {"c4": (200, (0, 0))}))
        raw, manifest, tile = (self.base / name for name in ("raw.npy", "frames.jsonl", "tile.json"))
        stack = np.random.default_rng(42).normal(200, 4, (200, 2, 3)).round()
        stack[::3] += 30
        np.save(raw, stack)
        manifest.write_text("".join(json.dumps(dict(index=i, name=f"{i}.fits", bytes=1)) + "\n" for i in range(200)))
        save_json(tile, dict(sensor="c4", shape_fyx=list(stack.shape), dtype=stack.dtype.str, active_origin_yx=[0, 0],
                             raw_npy_sha256=digest(raw), frames_sha256=digest(manifest)))
        prepare(raw, "c4", self.frozen, frame_manifest=manifest, source_metadata=tile, force_all=True,
                allow_nonpaper=True)
        with redirect_stdout(StringIO()):
            analyzer = RTNAnalyzer(fitter=CPUTrustRegion(max_nfev=12), logger=RunLogger(progress=False))
            analyzer.run_prepared(self.frozen, self.directory)
        row, = read(self.directory / "processing.jsonl")
        row.update(site="phoebe", scheduler="slurm", job_id=uuid7(), commit="a" * 40, source_dirty=False)
        write(self.directory / "processing.jsonl", [row])
        record = read_json(self.directory / "run.json")
        record.update(public_ids(row), revision={"commit": row["commit"], "source_changes": False})
        save_json(self.directory / "run.json", record)
        self.experiment = row["experiment_id"]
        for phase, name in gate.ARCHIVES.items():
            dest = self.archive / ("study" if phase == "initial" else "refined") / "c4/cpu/full"
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.directory / name, dest / Path(name).name)
        self.historical = self.archive / "study/c4/cpu/full/fits.npz"
        self.runs = [("pilot", "c4", "cpu", self.directory)]

    def check_run(self, passed=True):
        report = gate.verify(self.reference, self.archive, self.runs, experiment_id=self.experiment)
        self.assertNotIn(str(self.base), json.dumps(report, allow_nan=False))
        self.assertEqual(report["passed"], passed, report["runs"][0]["errors"])
        return report["runs"][0]

    def test_duplicate_run_ids_do_not_count_as_repeat_measurements(self):
        labels = self.runs + [("second", *self.runs[0][1:])]
        report = gate.verify(self.reference, self.archive, labels, experiment_id=self.experiment)
        self.assertIn("repeated_run_id", report["errors"])
        self.assertFalse(report["passed"])

    def test_pilot_without_external_telemetry_and_numeric_drift(self):
        run = self.check_run()
        self.assertEqual(run["status"], "exact")
        self.assertEqual(run["reconstruction"], "verified")
        self.assertEqual(run["initial"]["family_changed"], 0)
        change(self.historical, "g1_weighted_sse", lambda value: value + 1.)
        change(self.historical, "g3_params", lambda value: value + .5)
        run = self.check_run()
        self.assertEqual(run["status"], "drift")
        self.assertEqual(run["archives"]["initial"]["mismatches"], 2)
        self.assertEqual(run["initial"]["weighted_sse"]["families"]["1"]["max_abs_diff"], 1.)
        self.assertAlmostEqual(run["initial"]["params"]["fraction"], 1 / 6)

    def test_decisions_and_reconstruction_checked_independently(self):
        change(self.historical, "final_class", lambda value: 3 if value == 1 else 1)
        run = self.check_run(False)
        self.assertEqual(run["reconstruction"], "verified")
        self.assertEqual(run["initial"]["family_changed"], 1)
        self.assertEqual(run["initial"]["binary_changed"], 1)
        change(self.directory / "refined/fits.npz", "sensor_coords", lambda value: value + 1)
        run = self.check_run(False)
        self.assertEqual(run["reconstruction"], "invalid")
        self.assertEqual(run["refined"]["sensor_coords_changed"], 1)

    def test_historical_symlinks_rejected(self):
        original = self.historical.rename(self.base / "old.npz")
        self.historical.symlink_to(original)
        self.assertIn("initial_invalid", self.check_run(False)["errors"])

    def test_screen_only(self):
        prepared = self.base / "new/prepared"
        shutil.copytree(self.frozen, prepared)
        screens = [("test", "c4", prepared)]
        report = gate.verify(self.reference, self.archive, screens=screens)
        self.assertTrue(report["passed"])
        self.assertEqual(report["exact_archives"], 3)
        change(prepared / "screen.npz", "candidate_mask", lambda value: not value)
        report = gate.verify(self.reference, self.archive, screens=screens)
        self.assertFalse(report["passed"])
        self.assertFalse(report["screens"][0]["equal"]["candidate_mask"])

    def test_tracked_cli(self):
        config = gate.Config(None, {"RESULTS_ROOT": str(self.base / "tracking"), "SCHEDULER": "slurm"})
        self.enterContext(patch.object(gate.Config, "load", return_value=config))
        self.enterContext(patch("codes.modular.cluster.active_scheduler", return_value="slurm"))
        self.enterContext(patch.object(gate, "allocation", return_value=1))
        self.enterContext(patch("rtn.tracking.allocation_ids", return_value={
            "experiment_id": self.experiment, "job_id": uuid7(),
        }))
        self.enterContext(patch("rtn.tracking.revision", return_value={"commit": "b" * 40, "source_dirty": False}))
        terminal = StringIO()
        for status in ("completed", "failed"):
            output = self.base / (status + ".json")
            args = list(map(str, ("--reference", self.reference, "--archive", self.archive,
                                  "--output", output, "--run", *self.runs[0])))
            with redirect_stdout(terminal), redirect_stderr(terminal):
                if status == "failed":
                    (self.directory / "processing.jsonl").write_text("{}")
                    with self.assertRaises(ValueError):
                        gate.main(args)
                else:
                    gate.main(args)
            report = read_json(output)
            folder = by_id(config, report["run_id"])
            receipt, = read(folder / "receipt")
            self.assertEqual(receipt["status"], status)
            self.assertEqual(public_ids(report), public_ids(receipt))
            self.assertEqual((folder / "comparison").resolve(), output.resolve())
            self.assertEqual(report["runs"][0]["reconstruction"], "verified")
        self.assertNotIn(str(self.base), terminal.getvalue())
