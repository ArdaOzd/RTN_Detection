"""Exercise the actual analyzer, including logs, archive readback and replay."""

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from codes.modular.analyzer import Preparation, RTNAnalyzer
from codes.modular.anderson_darling import DitheredAD
from codes.modular.cluster import Config
from codes.modular.compare_data import digest, read_json
from codes.modular.cpu_fit import CPUTrustRegion
from codes.modular.images import ImageReader
from codes.modular.main import build_analyzer, main, submit
from codes.modular.run_logger import RunLogger
from codes.modular.selection import RefitSelection, ResidualSelector
from codes.modular.solver_study import METHODS
from codes.modular.verify_results import verify_prepared
from rtn.processing import read, valid_id
from rtn.tracking import by_id, spool
from scripts.sequence_stacks import write_stack


@dataclass(frozen=True)
class RangeScreen:
    name = "range"
    threshold: float = 10

    def start(self, n_frames):
        return self

    def classify(self, traces, valid):
        score = np.ptp(traces, axis=1)
        return score, valid & (score > self.threshold)

    def metadata(self):
        return {"threshold": self.threshold}


class AnalyzerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.raw = self.root / "source.npy"
        stack = np.random.default_rng(42).normal(200, 4, (200, 2, 3)).round()
        stack[::3] += 30
        np.save(self.raw, stack)
        self.analyzer = RTNAnalyzer(
            fitter=CPUTrustRegion(max_nfev=12), logger=RunLogger(progress=False),
            classifier=DitheredAD(dither_seed=23), preparation=Preparation(block_pixels=2),
        )

    def test_frames_last_matches_frame_first_and_replays_renamed_input(self):
        path = self.root / "other.npy"
        np.save(path, np.load(self.raw).transpose(1, 2, 0).copy())
        reader = ImageReader(npy_layout="frames-last")
        for scale in ("pixel", "tile"):
            base = replace(self.analyzer, preparation=Preparation(clip_scale=scale, block_pixels=4))
            reference = base.run(self.raw, self.root / ("ref-" + scale), sensor="c5")
            result = replace(base, reader=reader).run(path, self.root / scale, sensor="c5")
            saved = RunLogger.verify(result.output)
            self.assertEqual(saved["recipe"]["reader"]["npy_layout"], "frames-last")
            self.assertEqual(saved["input"]["raw_sha256"], digest(path))
            self.assertEqual(saved["input"]["shape"], [200, 2, 3])
            row, = read(result.output / "processing.jsonl")
            self.assertEqual((row["images_read"], row["frames"], row["pixels"]), (0, 200, 6))
            for file, sha in saved["artifacts"].items():
                if file.endswith(".npz"):
                    self.assertEqual(sha, digest(reference.output / file), file)
            metadata, _, _, summary = verify_prepared(result.prepared, "c5", False, None, None, path, None)
            self.assertEqual(metadata["raw_layout"], "frames-last")
            self.assertEqual(summary["raw_histograms_verified"], 6)
        moved = path.rename(self.root / "renamed.npy")
        replay = RTNAnalyzer.replay(result.output, moved, self.root / "replay")
        self.assertTrue(RunLogger.verify(replay.output)["replay_verified"])

    def test_legacy_npy_replay_does_not_infer_layout_from_a_new_filename(self):
        first = self.analyzer.run(self.raw, self.root / "old", sensor="c4")
        receipt = first.output / "run.json"
        data = read_json(receipt)
        del data["recipe"]["reader"]["npy_layout"]
        receipt.write_text(json.dumps(data))
        moved = self.raw.rename(self.root / "renamed_1q1b.npy")
        replay = RTNAnalyzer.replay(first.output, moved, self.root / "replay")
        self.assertTrue(RunLogger.verify(replay.output)["replay_verified"])

    def test_layout_option_survives_submission(self):
        args = ["analyze", str(self.raw), str(self.root / "new"), "--sensor", "c4",
                "--npy-layout", "frames-last", "--submit"]
        with patch("sys.argv", args), patch("codes.modular.main.submit") as launch:
            main()
        forwarded = launch.call_args.args[2]
        self.assertEqual(forwarded[forwarded.index("--npy-layout") + 1], "frames-last")

    def test_published_first_block_matches_c5_fits_on_the_same_top_left_pixels(self):
        folder = self.root / "example_1q"
        folder.mkdir()
        files = []
        rng = np.random.default_rng(42)
        for i in range(10):
            image = rng.integers(32766, 32771, size=(258, 261), dtype=np.uint16)
            image[13, 51] += 30 * (i % 2)
            frame = folder / f"{i}.fits"
            hdu = fits.CompImageHDU(image, compression_type="RICE_1", tile_shape=(1, 261))
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(frame)
            files.append(frame)
        manifest = self.root / "files.json"
        manifest.write_text(json.dumps([[str(path) for path in files]]))
        write_stack(folder, files)
        direct = replace(self.analyzer, preparation=Preparation(), classifier=RangeScreen(),
                         fitter=CPUTrustRegion(components=1))
        fits_reader = ImageReader(roi=(0, 256, 0, 256))
        reference = replace(direct, reader=fits_reader).run(manifest, self.root / "fits", sensor="c5")
        with patch("astropy.io.fits.open", side_effect=AssertionError):
            result = direct.run(self.root / "example_1q1b.npy", self.root / "mapped", sensor="c5")
        saved = RunLogger.verify(result.output)
        self.assertEqual(saved["input"]["origin"], [0, 0])
        self.assertEqual(saved["input"]["shape"], [10, 256, 256])
        self.assertEqual(saved["stages"]["fit"]["candidates"], 1)
        self.assertEqual(saved["input"]["artifact_sha256"], RunLogger.verify(reference.output)["input"]["artifact_sha256"])
        self.assertEqual(digest(result.final / "fits.npz"), digest(reference.final / "fits.npz"))

    def test_round_trip_rejects_input_drift_and_tampering(self):
        result = self.analyzer.run(self.raw, self.root / "first", sensor="c4")
        saved = RunLogger.verify(result.output)
        row, = read(result.output / "processing.jsonl")
        for key in ("experiment_id", "run_id"):
            self.assertEqual(row[key], valid_id(saved[key]))
        self.assertEqual((row["status"], row["frames"], row["pixels"], row["candidates"]),
                         ("completed", 200, 6, 6))
        self.assertEqual(row["images_read"], 0)
        self.assertGreater(row["elapsed_s"], 0)
        self.assertEqual(saved["input"]["raw_sha256"], digest(self.raw))
        self.assertEqual(saved["stages"]["fit"]["candidates"], 6)
        self.assertEqual(saved["stages"]["refine"]["status"], "complete")
        self.assertEqual(saved["recipe"]["classifier_settings"]["dither_seed"], 23)
        self.assertEqual(saved["recipe"]["fitter"]["max_nfev"], 12)
        self.assertIn("codes/modular/cpu_fit.py", saved["source_sha256"])
        self.assertIsNotNone(result.refined)
        self.assertEqual(saved["artifacts"]["policy.json"],
                         read_json(result.final / "metadata.json")["refinement_policy_sha256"])
        for path in result.output.rglob("*.json"):
            self.assertNotIn(str(self.root), path.read_text())
            self.assertNotIn(self.raw.name, path.read_text())
        if saved["revision"] is not None:
            self.assertRegex(saved["revision"]["commit"], r"^[0-9a-f]{40,64}$")
            self.assertIsInstance(saved["revision"]["source_changes"], bool)
        # A fresh checkout only needs the compact receipt and original ordered source.
        receipt = self.root / "receipt"
        receipt.mkdir()
        (receipt / "run.json").write_bytes((result.output / "run.json").read_bytes())
        replay = RTNAnalyzer.replay(receipt, self.raw, self.root / "second")
        replay_row, = read(replay.output / "processing.jsonl")
        self.assertEqual(row["experiment_id"], replay_row["experiment_id"])
        self.assertEqual(row["run_id"], replay_row["replay_of"])
        self.assertNotEqual(row["run_id"], replay_row["run_id"])
        self.assertTrue(RunLogger.verify(replay.output)["replay_verified"])
        self.assertEqual(digest(result.final / "fits.npz"), digest(replay.final / "fits.npz"))
        with self.assertRaises(FileExistsError):
            self.analyzer.run(self.raw, result.output, sensor="c4")
        np.save(self.raw, np.load(self.raw)[::-1].copy())
        with self.assertRaisesRegex(ValueError, "Replay input"):
            RTNAnalyzer.replay(result.output, self.raw, self.root / "drift")
        self.assertFalse((self.root / "drift/initial").exists())
        (result.final / "trials.npz").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "artifact"):
            RunLogger.verify(result.output)

    def test_custom_screen_selection_and_prepared_reuse(self):
        analyzer = replace(self.analyzer, classifier=RangeScreen(threshold=20),
                           selection=RefitSelection(selectors=(ResidualSelector(projection_margin=0),)))
        result = analyzer.run(self.raw, self.root / "custom", sensor="c5")
        meta = read_json(result.final / "metadata.json")
        self.assertEqual(set(meta["refinement_diagnostics"]["3"]), {"residual"})
        with self.assertRaisesRegex(ValueError, "classifier type"):
            RTNAnalyzer.replay(result.output, self.raw, self.root / "missing")
        replay = RTNAnalyzer.replay(result.output, self.raw, self.root / "replay",
                                    classifier_types=(RangeScreen,))
        self.assertTrue(RunLogger.verify(replay.output)["replay_verified"])
        alternate = replace(self.analyzer, fitter=CPUTrustRegion(components=1))
        with patch("codes.modular.analyzer.prepare", side_effect=AssertionError):
            refit = alternate.run_prepared(result.prepared, self.root / "reuse")
            self.assertIsNone(refit.refined)
            self.assertEqual(refit.final, refit.initial)
            self.assertNotIn("classifier", RunLogger.verify(refit.output)["recipe"])
            RTNAnalyzer.replay(refit.output, result.prepared, self.root / "reuse_again")
            RunLogger.verify(refit.output, prepared=result.prepared)
            (result.prepared / "hist.npz").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "reused preparation"):
                RunLogger.verify(refit.output, prepared=result.prepared)
        with self.assertRaisesRegex(ValueError, "original fitter"):
            alternate.fitter.refine(result.prepared, result.initial, self.root / "bad", analyzer.selection)

    def test_empty_screen_on_serial_and_schedulers(self):
        analyzer = replace(self.analyzer, classifier=RangeScreen(1000))
        environments = {
            "local": {},
            "slurm": {"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "1"},
            "pbs": {"PBS_JOBID": "1", "PBS_NCPUS": "1"},
        }
        for scheduler, environment in environments.items():
            with (patch.dict(os.environ, environment, clear=True),
                  patch("rtn.tracking.spool", return_value=self.root / "receipts"),
                  patch("codes.modular.cluster.CONFIG_FILE", self.root / "no-config")):
                result = analyzer.run(self.raw, self.root / scheduler, sensor="c4")
                self.assertIsNone(result.refined)
                with np.load(result.final / "fits.npz") as archive:
                    self.assertEqual(archive["g5_params"].shape, (0, 8))
                self.assertEqual(RunLogger.verify(result.output)["stages"]["refine"]["status"], "skipped")
                row, = read(result.output / "processing.jsonl")
                self.assertEqual("job_id" in row, scheduler != "local")

    def test_fits_manifest_order_origin_and_single_centering(self):
        manifest = self.root / "ordered.json"
        files = []
        for i in (0, 3, 5, 1, 7, 2):
            name = f"frame{i}.fits"
            fits.PrimaryHDU(np.arange(20, dtype=np.int16).reshape(4, 5) + i).writeto(self.root / name)
            files.append(name)
        manifest.write_text(json.dumps([files]))
        reader = ImageReader(roi=(1, 3, 2, 5))
        with TemporaryDirectory() as scratch:
            stack = reader.read(manifest, "c4", Path(scratch))
            np.testing.assert_array_equal(np.load(stack.raw)[:, 0, 0], [7, 10, 12, 8, 14, 9])
        analyzer = replace(self.analyzer, reader=reader, fitter=CPUTrustRegion(components=1))
        result = analyzer.run(manifest, self.root / "fits", sensor="c4")
        row, = read(result.output / "processing.jsonl")
        self.assertEqual((row["images_read"], row["pixels"], row["blocks"]), (6, 6, 1))
        self.assertEqual(RunLogger.verify(result.output)["input"]["source_sha256"], digest(manifest))
        self.assertEqual(read_json(result.prepared / "metadata.json")["origin"], [1, 2])
        with np.load(result.prepared / "screen.npz") as screen:
            self.assertEqual(screen["median"][0, 0], 9.5)
        manifest.write_text(json.dumps([files, files]))
        with self.assertRaisesRegex(ValueError, "one FITS acquisition"):
            analyzer.run(manifest, self.root / "groups", sensor="c4")

    def test_failed_stage_only_records_exception_type(self):
        with self.assertRaises(FileNotFoundError):
            self.analyzer.run(self.root / "missing.npy", self.root / "failed", sensor="c4")
        log = read_json(self.root / "failed/run.json")
        row, = read(self.root / "failed/processing.jsonl")
        self.assertEqual((row["status"], row["end_reason"]), ("failed", "ingest-failed"))
        self.assertNotIn("missing.npy", json.dumps(row))
        self.assertEqual(log["status"], "failed")
        self.assertEqual(log["stages"]["ingest"]["status"], "failed")
        self.assertEqual(log["error_type"], "FileNotFoundError")
        self.assertNotIn("missing.npy", json.dumps(log))
        self.assertFalse((self.root / "failed/initial").exists())

    def test_unseeded_randomness_cannot_silently_break_replay(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            Preparation(split_seed=None)
        with self.assertRaisesRegex(ValueError, "seed"):
            replace(self.analyzer, classifier=DitheredAD(dither_seed=None)).run(
                self.raw, self.root / "random", sensor="c4")

    def test_every_method_has_its_own_module_and_auto_allocation(self):
        self.assertEqual(len({method.__module__ for method in METHODS.values()}), len(METHODS))
        for name in ("cpu", "trf", "lm", "varpro", "adam", "fused"):
            fitter = build_analyzer(name).fitter
            self.assertTrue(callable(fitter.fit) and callable(fitter.refine))
            self.assertEqual(fitter.requires_cuda, name != "cpu")
            with (patch.dict(os.environ, {}, clear=True),
                  patch("codes.modular.cluster.CONFIG_FILE", self.root / "no-config"),
                  patch("codes.modular.main.subprocess.run") as launch):
                settings = {"CPU_QUEUE": "cpu-queue", "GPU_QUEUE": "gpu-queue", "GPU_TYPE": "gpu-model",
                            "RESULTS_ROOT": str(self.root / "output")}
                arguments = ["input with spaces", "result", "--method", name]
                for scheduler, job_id in (("slurm", "42;cluster"), ("pbs", "42.batch")):
                    launch.return_value.stdout = job_id
                    config = Config(self.root / ".config", {**settings, "SCHEDULER": scheduler})
                    submit(name, "00:20:00", arguments, config=config)
                    self.assertEqual(launch.call_args.kwargs["cwd"], self.root / "output/scheduler-logs")
                    self.assertTrue(launch.call_args.kwargs["cwd"].is_dir())
                    args = launch.call_args.args[0]
                    receipt, = read(spool(config) / (valid_id(args[-6]) + ".job"))
                    self.assertEqual(receipt["row"]["experiment_id"], valid_id(args[-7]))
                    self.assertEqual(receipt["row"]["reserved_s"], 1200)
                    self.assertEqual(receipt["number"], "42")
                    self.assertEqual(receipt["row"]["cpus"], 6 if name == "cpu" else 4)
                    for role in ("stdout", "stderr"):
                        self.assertIn(args[-6] + "." + role, args)
                        self.assertTrue((by_id(config, args[-6]) / role).is_symlink())
                    device = "cpu" if name == "cpu" else "cuda"
                    self.assertEqual(args[-5:], [device, *arguments])
                    if scheduler == "slurm":
                        self.assertEqual(args[0], "sbatch")
                        self.assertIn(f"--cpus-per-task={6 if name == 'cpu' else 4}", args)
                        self.assertIn(f"--partition={'cpu' if name == 'cpu' else 'gpu'}-queue", args)
                        self.assertEqual("--gres=gpu:gpu-model:1" in args, name != "cpu")
                    else:
                        self.assertEqual(args[0], "qsub")
                        self.assertIn(f"{'cpu' if name == 'cpu' else 'gpu'}-queue", args)
                        self.assertIn("walltime=00:20:00", args)
                        self.assertIn("select=1:ncpus=6:mem=8gb" if name == "cpu" else
                                      "select=1:ncpus=4:mem=16gb:ngpus=1:gpu_type=gpu-model", args)
                if name != "cpu":
                    with self.assertRaisesRegex(RuntimeError, "allocation"):
                        fitter.resources()
                else:
                    self.assertEqual(fitter.resources()["device"], "cpu")
