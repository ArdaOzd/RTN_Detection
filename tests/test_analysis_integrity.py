"""Synthetic, path-free fixtures covering the modular analyzer's artifact layouts."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

import numpy as np

from scripts.analysis_integrity import compare, main, snapshot


def _write(path, data):
    path.write_text(json.dumps(data))


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _run(root, method="cpu", sensor="c4", timing=1):
    """Only make archives, never run a solver."""
    for name in ("initial", "refined"):
        stage = root / name
        stage.mkdir(parents=True)
        np.savez_compressed(stage / "fits.npz", final=np.array([1, 3, 5], dtype="u1"),
                            g3_params=np.arange(12.0).reshape(3, 4), g5_errors=[np.nan, np.inf])
        meta = {"fits_sha256": _sha(stage / "fits.npz"), "resources": {"wall_seconds": timing},
                "sensor": sensor, "backend": method, "backend_options": {"max_nfev": 400},
                "run_config": {"source_sha256": {"solver.py": str(timing)}, "workers": timing},
                "prepared_metadata_sha256": str(timing) * 64}
        if name == "refined":
            np.savez(stage / "trials.npz", rows=[0, 2], scan_flags=[True, False], scan_costs=[1e-12, 0.0])
            meta.update(trials_sha256=_sha(stage / "trials.npz"), refinement_fingerprint=str(timing),
                        refinement_config={"absolute_tolerance": 1e-8, "baseline_metadata_sha256": str(timing)})
        _write(stage / "metadata.json", meta)
    _write(root / "policy.json", {"seed": 42, "families": {}})
    artifacts = {str(f.relative_to(root)): _sha(f) for f in root.rglob("*") if f.is_file()}
    run = dict(experiment_id=str(uuid4()), job_id=str(uuid4()), run_id=str(uuid4()), status="complete",
               stages={"refine": {"status": "complete"}}, artifacts=artifacts, private_path="do-not-copy",
               recipe={"method": method, "sensor": sensor, "reuse_prepared": True, "fitter": {"max_nfev": 400}},
               input={"sensor": sensor, "raw_sha256": "a" * 64, "prepared_metadata_sha256": str(timing) * 64,
                      "ordered_frame_manifest_sha256": "b" * 64}, wall_seconds=timing)
    _write(root / "run.json", run)
    return run


class AnalysisIntegrityTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a, self.b = self.root / "a", self.root / "b"
        self.a.mkdir()
        self.b.mkdir()

    def test_six_methods_two_cameras_complete_scientific_equality(self):
        for camera in ("c4", "c5"):
            for method in ("cpu", "adam", "fused", "lm", "trf", "varpro"):
                _run(self.a / camera / method, method, camera)
                _run(self.b / camera / method, method, camera, timing=2)
        report = compare(self.a, self.b)
        self.assertTrue(report["scientific_equal"])
        self.assertTrue(report["bitwise_equal"])
        self.assertTrue(report["input_equal"])
        self.assertFalse(report["input_metadata_equal"])
        self.assertFalse(report["identical"])
        self.assertEqual(len(report["arrays"]), 12 * 9)
        self.assertEqual(report["before"]["file_count"], 12 * 7)
        self.assertNotIn("do-not-copy", json.dumps(report, allow_nan=False))
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_run_validation_and_changed_settings(self):
        saved = _run(self.a)
        run = _run(self.b)
        meta = snapshot(self.a)["files"]["run.json"]["metadata"]
        for key in ("experiment_id", "job_id", "run_id"):
            self.assertEqual(meta[key], saved[key])
        self.assertEqual(meta["input"] | meta["input_metadata"], saved["input"])
        run["recipe"]["fitter"]["max_nfev"] += 1
        _write(self.b / "run.json", run)
        report = compare(self.a, self.b)
        self.assertFalse(report["settings_equal"])
        self.assertFalse(report["scientific_equal"])
        self.assertTrue(report["numerical_equal"])
        run["input"]["ordered_frame_manifest_sha256"] = "0" * 64
        _write(self.b / "run.json", run)
        self.assertFalse(compare(self.a, self.b)["input_equal"])
        metadata = self.b / "refined/metadata.json"
        stage = json.loads(metadata.read_text())
        stage["refinement_config"]["absolute_tolerance"] *= 2
        _write(metadata, stage)
        self.assertIn("refined/metadata.json", compare(self.a, self.b)["metadata_changes"]["settings_sha256"])
        self.assertTrue(snapshot(self.b)["issues"])
        (self.a / "refined/trials.npz").unlink()
        report = compare(self.a, self.a)
        self.assertTrue(report["before"]["issues"])
        self.assertFalse(report["scientific_equal"])

    def test_memmap_prepared_payload_hashes_and_chunked_drift(self):
        for root in (self.a, self.b):
            stack = np.lib.format.open_memmap(root / "raw.npy", "w+", dtype=">u2", shape=(3, 4, 5))
            stack[:] = np.arange(60).reshape(stack.shape)
            stack.flush()
            del stack
            for name in ("hist", "all_hist", "screen"):
                np.savez_compressed(root / (name + ".npz"), data=np.arange(50, dtype="i8"))
            (root / "trace.log").write_text("private contents")
        with patch("scripts.analysis_integrity.CHUNK", 32), patch("numpy.load", side_effect=AssertionError):
            inventory = snapshot(self.a)
            raw = inventory["files"]["raw.npy"]
            self.assertEqual(raw["sha256"], _sha(self.a / "raw.npy"))
            self.assertEqual(raw["arrays"][""]["sha256"], sha256(np.arange(60, dtype=">u2").tobytes()).hexdigest())
            self.assertEqual(inventory["array_count"], 4)
            self.assertEqual(inventory["file_count"], 5)
            self.assertTrue(compare(self.a, self.b)["identical"])
            values = np.arange(60, dtype=">u2").reshape(3, 4, 5)
            values.flat[0], values.flat[-1] = 4, 0
            np.save(self.b / "raw.npy", values)
            report = compare(self.a / "raw.npy", self.b / "raw.npy")
            self.assertFalse(report["input_equal"])
            self.assertEqual(report["arrays"][0]["mismatches"], 2)
            self.assertEqual(report["arrays"][0]["max_abs_diff"], 59)

    def test_ordered_frames_and_memmap_measurement_receipts(self):
        for i, root in enumerate((self.a, self.b)):
            np.save(root / "raw.npy", np.zeros((2, 1, 1), dtype="u2"))
            (root / "frames.jsonl").write_text('{"index":0}\n{"index":1}\n')
            _write(root / "tile.json", {"source_acquisition": "do-not-copy",
                                       "frames_sha256": _sha(root / "frames.jsonl"),
                                       "raw_npy_sha256": _sha(root / "raw.npy")})
            prepared = root / "prepared"
            prepared.mkdir()
            np.savez(prepared / "hist.npz", counts=[1, 2])
            data = {"sensor": "c4", "raw_sha256": _sha(root / "raw.npy"),
                    "artifact_sha256": {"hist.npz": _sha(prepared / "hist.npz")}}
            _write(root / "measurement.json", dict(data, run_id=str(uuid4()), prepare_s=2 + i))
            if i:
                data.update(workers=2, requested_workers=2, component_worker_seconds={"bin": 1})
            _write(prepared / "metadata.json", data)
        report = compare(self.a, self.b)
        self.assertTrue(report["scientific_equal"])
        self.assertIn("run_id", report["after"]["files"]["measurement.json"]["metadata"])
        self.assertNotIn("do-not-copy", json.dumps(report))
        (self.b / "frames.jsonl").write_text('{"index":1}\n{"index":0}\n')
        report = compare(self.a, self.b)
        self.assertFalse(report["input_equal"])
        self.assertTrue(report["after"]["issues"])
        np.savez(self.b / "prepared/hist.npz", counts=[2, 1])
        self.assertIn("prepared/hist.npz", compare(self.a, self.b)["metadata_changes"]["input_files"])

    def test_incomplete_run_preserves_inventory_and_fails_closed(self):
        np.save(self.a / "raw.npy", [1])
        _write(self.a / "run.json", {"status": "failed", "error_type": "Exception", "private_path": "do-not-copy"})
        report = compare(self.a, self.a)
        self.assertTrue(report["before"]["issues"])
        self.assertFalse(report["scientific_equal"])
        self.assertNotIn("do-not-copy", json.dumps(report))

    def test_exact_drift_labels_params_trials_infinity_and_extreme_integers(self):
        for i, root in enumerate((self.a, self.b)):
            np.savez_compressed(root / "fits.npz", final=np.array([1, 3 + 2 * i], dtype="u1"),
                                g3_params=[np.nan, np.inf, np.inf * (-1)**i, 1 + np.finfo(float).eps * i],
                                g5_status=np.array([-(2**63) if i else 2**63 - 1], dtype="i8"))
            np.savez(root / "trials.npz", rows=np.array([], dtype="i8"), trigger_flags=[bool(i)],
                     costs=[np.nan if i else 0.0], label="x" if i else "y")
        report = compare(self.a, self.b)
        self.assertFalse(report["numerical_equal"])
        rows = {r["name"]: r for r in report["arrays"]}
        self.assertEqual(rows["final"]["max_abs_diff"], 2)
        self.assertEqual(rows["g3_params"]["mismatches"], 2)
        self.assertEqual(rows["g3_params"]["nonfinite_mismatches"], 1)
        self.assertEqual(rows["g3_params"]["max_abs_diff"], np.finfo(float).eps)
        self.assertEqual(rows["g5_status"]["max_abs_diff"], 2**64 - 1)
        self.assertEqual(rows["trigger_flags"]["mismatches"], 1)
        self.assertEqual(rows["costs"]["nonfinite_mismatches"], 1)
        self.assertEqual(rows["label"]["mismatches"], 1)
        self.assertEqual(rows["rows"]["elements"], 0)
        json.dumps(report, allow_nan=False)

    def test_nan_payload_signed_zero_and_zip_encoding(self):
        values = np.array([np.nan, -0.0])
        np.savez(self.a / "fits.npz", params=values)
        np.savez_compressed(self.b / "fits.npz", params=values)
        report = compare(self.a, self.b)
        self.assertTrue(report["bitwise_equal"])
        self.assertFalse(report["identical"])
        values.view(np.uint64)[0] += np.uint64(1)
        values[1] = 0.0
        np.savez(self.b / "fits.npz", params=values)
        report = compare(self.a, self.b)
        self.assertFalse(report["bitwise_equal"])
        self.assertTrue(report["numerical_equal"])
        self.assertEqual(report["arrays"][0]["bitwise_mismatches"], 2)

    def test_missing_extra_header_and_empty_coverage(self):
        self.assertFalse(compare(self.a, self.b)["scientific_equal"])
        data = np.ones((3, 4))
        np.savez(self.a / "fits.npz", x=data, y=data, z=data, old=[0])
        np.savez(self.b / "fits.npz", x=data.astype("f4"), y=data.ravel(), z=np.asfortranarray(data), new=[0])
        np.save(self.a / "other.npy", data)
        report = compare(self.a, self.b)
        self.assertFalse(report["numerical_equal"])
        self.assertEqual(report["files"]["missing"], ["other.npy"])
        rows = {r["name"]: r for r in report["arrays"]}
        self.assertEqual([rows[k]["fields"] for k in "xyz"], [["dtype"], ["shape"], ["order"]])
        self.assertEqual(rows["old"]["status"], "missing")
        self.assertEqual(rows["new"]["status"], "added")

    def test_unsafe_or_malformed_artifacts_fail_closed(self):
        link = self.a / "link"
        link.symlink_to(self.b)
        for path in (self.a, link):
            with self.assertRaises(ValueError):
                snapshot(path)
        link.unlink()
        path = self.a / "raw.npy"
        np.save(path, np.array([None], dtype=object))
        with self.assertRaises(ValueError):
            snapshot(path)
        np.save(path, [1])
        for payload in (path.read_bytes()[:-1], path.read_bytes() + b"extra"):
            path.write_bytes(payload)
            with self.assertRaises(ValueError):
                snapshot(path)
        with ZipFile(self.b / "fits.npz", "w") as archive:
            archive.writestr("../bad.npy", b"")
        with self.assertRaises(ValueError):
            snapshot(self.b)

    def test_cli_private_exclusive_outputs(self):
        np.save(self.a / "raw.npy", [1])
        np.save(self.b / "raw.npy", [2])
        output = self.root / "snapshot.json"
        console = StringIO()
        with redirect_stdout(console), redirect_stderr(console):
            self.assertEqual(main(["snapshot", str(self.a), "--output", str(output)]), 0)
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(output.read_text()), snapshot(self.a))
            self.assertEqual(main(["compare", str(self.a), str(self.b), "--output", str(self.root / "diff.json")]), 1)
            with self.assertRaises(FileExistsError):
                main(["snapshot", str(self.a), "--output", str(output)])
            with self.assertRaises(ValueError):
                main(["snapshot", str(self.a), "--output", str(self.a / "bad.json")])
            (self.root / ".git").mkdir()
            with self.assertRaises(ValueError):
                main(["snapshot", str(self.a), "--output", str(self.root / "bad.json")])
        self.assertEqual(console.getvalue(), "")
