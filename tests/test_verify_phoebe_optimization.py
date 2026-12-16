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


class PhoebeHistoryTests(unittest.TestCase):
    def test_retained_comparisons_fit_the_exceptions(self):
        study = Path(__file__).resolve().parents[1] / "results/modular/phoebe-optimization-20261215"
        report = read_json(study / "verify.json")
        artifacts = read_json(gate.STUDY_MANIFEST)["artifacts"]
        checked = 0
        for item in report["runs"] + report["screens"]:
            for phase, archive in item["archives"].items():
                self.assertTrue(gate._matches_history(archive, item["camera"], phase, item.get("method")))
                if "method" in item:
                    path = gate._historical_path(item["camera"], item["method"], phase)
                    self.assertEqual(archive["sha256"]["historical"], artifacts[path.as_posix()]["sha256"])
                    checked += 1
        self.assertEqual(checked, 45)

    def test_trial_tolerance_is_camera_and_field_specific(self):
        diff = dict(status="changed", field="g3_nested_seed_weighted_sse", nonfinite_mismatches=0,
                    max_abs_diff=1e-12)
        archive = dict(drift=[diff], numerical_equal=False)
        self.assertTrue(gate._matches_history(archive, "c5", "trials", "cpu"))
        self.assertFalse(gate._matches_history(archive, "c4", "trials", "cpu"))
        diff["field"] = "g5_nested_seed_weighted_sse"
        self.assertFalse(gate._matches_history(archive, "c5", "trials", "cpu"))

    def test_signed_zero_is_numerically_equal_but_not_bitwise_equal(self):
        with TemporaryDirectory() as folder:
            old, new = (Path(folder) / arm / "fits.npz" for arm in ("old", "new"))
            for path, zero in ((old, -0.), (new, 0.)):
                path.parent.mkdir()
                np.savez(path, g3_params=[zero])
            archive = gate._archive(old, new)
        self.assertTrue(gate._matches_history(archive, "c4", "initial", "cpu"))
        self.assertTrue(archive["numerical_equal"])
        self.assertFalse(archive["bitwise_equal"])
        self.assertEqual(archive["drift"][0]["status"], "bits")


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

    def study_manifest(self):
        manifest = self.base / "manifest.json"
        artifacts = {path.relative_to(self.archive).as_posix(): {"sha256": digest(path)}
                     for path in self.archive.rglob("*.npz")}
        save_json(manifest, {"artifacts": artifacts})
        return manifest

    def test_receipt_recipe_must_match_effective_settings(self):
        path = self.directory / "run.json"
        original = path.read_bytes()
        for section, key in (("fitter", "max_nfev"), ("selection", "seed")):
            with self.subTest(section=section):
                record = json.loads(original)
                record["recipe"][section][key] += 1
                save_json(path, record)
                run = self.check_run(False)
                self.assertEqual(run["errors"], ["settings"])
                self.assertEqual(run["reconstruction"], "verified")
                self.assertTrue(all(item["exact"] for item in run["archives"].values()))

    def test_tracked_study_requires_default_fitter_and_original_archives(self):
        manifest = self.study_manifest()

        def verify():
            return gate.verify(self.reference, self.archive, self.runs,
                               experiment_id=self.experiment, manifest=manifest)

        # The six-pixel fixture uses a reduced iteration budget.
        self.assertEqual(verify()["runs"][0]["errors"], ["settings"])
        with patch.dict(gate.STUDY_FITTERS, cpu=lambda: CPUTrustRegion(max_nfev=12)):
            self.assertTrue(verify()["passed"])
            path = self.archive / "refined/c4/cpu/full/trials.npz"
            change(path, "g3_residual_scan_seed_weighted_sse", lambda value: np.nextafter(value, np.inf))
            report = verify()
            self.assertFalse(report["passed"])
            self.assertEqual(report["runs"][0]["errors"], ["trials_historical"])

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
        run = self.check_run(False)
        self.assertEqual(run["status"], "failed")
        self.assertIn("initial_drift", run["errors"])
        self.assertEqual(run["initial"]["family_changed"], 0)
        self.assertEqual(run["archives"]["initial"]["mismatches"], 2)
        self.assertEqual(run["initial"]["weighted_sse"]["families"]["1"]["max_abs_diff"], 1.)
        self.assertAlmostEqual(run["initial"]["params"]["fraction"], 1 / 6)

    def test_bic_choice_cannot_change_with_unchanged_final_class(self):
        change(self.historical, "bic_class", lambda value: 3 if value == 1 else 1)
        run = self.check_run(False)
        self.assertIn("initial_decisions", run["errors"])
        self.assertEqual(run["initial"]["bic_changed"], 1)
        self.assertEqual(run["initial"]["family_changed"], 0)

    def test_bic_score_must_match_even_when_choices_match(self):
        change(self.historical, "g3_bic", lambda value: np.nextafter(value, np.inf))
        run = self.check_run(False)
        self.assertIn("initial_drift", run["errors"])
        self.assertEqual(run["initial"]["bic_changed"], 0)
        self.assertEqual(run["initial"]["bic"]["changed"], 1)

    def test_only_small_finite_cpu_trial_seed_drift_passes(self):
        path = self.archive / "refined/c4/cpu/full/trials.npz"
        key = "g3_residual_scan_seed_weighted_sse"
        change(path, key, lambda value: np.nextafter(value, np.inf))
        run = self.check_run()
        self.assertEqual(run["status"], "drift")
        archive = run["archives"]["trials"]
        self.assertFalse(archive["numerical_equal"])
        self.assertFalse(gate._matches_history(archive, "c4", "trials", "trf"))
        self.assertFalse(gate._matches_history(archive, "c4", "refined", "cpu"))
        change(path, key, lambda value: value + 1.)
        self.assertIn("trials_drift", self.check_run(False)["errors"])
        change(path, key, lambda value: np.nan)
        run = self.check_run(False)
        self.assertIn("trials_drift", run["errors"])
        self.assertEqual(run["archives"]["trials"]["drift"][0]["nonfinite_mismatches"], 1)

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

    def test_tracked_screen_needs_independent_measurement_and_unique_run(self):
        prepared = self.base / "new/prepared"
        shutil.copytree(self.frozen, prepared)

        def verify(*directories):
            screens = [(f"sample-{i}", "c4", path) for i, path in enumerate(directories)]
            return gate.verify(self.reference, self.archive, screens=screens, experiment_id=self.experiment)

        self.assertFalse(verify(self.frozen)["passed"])
        self.assertFalse(verify(prepared)["passed"])
        meta = read_json(prepared / "metadata.json")
        record = {k: meta[k] for k in ("artifact_sha256", "raw_sha256", "ordered_frame_manifest_sha256")}
        record.update(camera="c4", experiment_id=self.experiment, job_id=uuid7(), run_id=uuid7())
        receipt = prepared.parent / "screening.json"
        save_json(receipt, record)
        self.assertTrue(verify(prepared)["passed"])
        self.assertIn("repeated_run_id", verify(prepared, prepared)["errors"])
        save_json(receipt, dict(record, ordered_frame_manifest_sha256="0" * 64))
        self.assertFalse(verify(prepared)["passed"])

    def test_ad_roundoff_and_nonfinite_change(self):
        prepared = self.base / "new/prepared"
        shutil.copytree(self.frozen, prepared)
        for value, expected in ((lambda x: np.nextafter(x, np.inf), True), (lambda x: np.inf, False)):
            path = prepared / "screen.npz"
            change(path, "ad", value)
            meta = read_json(prepared / "metadata.json")
            meta["artifact_sha256"]["screen.npz"] = digest(path)
            save_json(prepared / "metadata.json", meta)
            report = gate.verify(self.reference, self.archive, screens=[("test", "c4", prepared)])
            self.assertEqual(report["passed"], expected)
            self.assertEqual(report["screens"][0]["errors"], [] if expected else ["screen.npz_drift"])

    def test_tracked_cli(self):
        config = gate.Config(None, {"RESULTS_ROOT": str(self.base / "tracking"), "SCHEDULER": "slurm"})
        self.enterContext(patch.object(gate, "STUDY_MANIFEST", self.study_manifest()))
        self.enterContext(patch.dict(gate.STUDY_FITTERS, cpu=lambda: CPUTrustRegion(max_nfev=12)))
        self.enterContext(patch.object(gate.Config, "load", return_value=config))
        self.enterContext(patch("codes.modular.cluster.active_scheduler", return_value="slurm"))
        self.enterContext(patch.object(gate, "allocation", return_value=1))
        self.enterContext(patch("rtn.tracking.allocation_ids", return_value={
            "experiment_id": self.experiment, "job_id": uuid7(),
        }))
        self.enterContext(patch("rtn.tracking.revision", return_value={"commit": "b" * 40, "source_dirty": False}))
        self.enterContext(patch.dict("os.environ", RTN_SUBMITTED_COMMIT="b" * 40))
        terminal = StringIO()
        for status in ("completed", "failed"):
            output = config.path("RESULTS_ROOT") / (status + ".json")
            args = list(map(str, ("--reference", self.reference, "--archive", self.archive,
                                  "--output", output, "--run", *self.runs[0])))
            with redirect_stdout(terminal), redirect_stderr(terminal):
                if status == "completed":
                    outside = args.copy()
                    outside[outside.index("--output") + 1] = str(self.base / "outside.json")
                    with self.assertRaisesRegex(ValueError, "RESULTS_ROOT"):
                        gate.main(outside)
                    with patch.dict("os.environ", RTN_SUBMITTED_COMMIT="c" * 40), self.assertRaisesRegex(
                            RuntimeError, "checkout"):
                        gate.main(args)
                    self.assertFalse(output.exists())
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
