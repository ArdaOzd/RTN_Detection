"""Synthetic mapped stacks and isolated scheduler receipts."""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from codes.modular import mapped_screening
from codes.modular.cluster import Config
from codes.modular.compare_data import PAPER_TILES, digest, prepare, read_json
from rtn.processing import public_ids, read, uuid7, validate_row
from rtn.tracking import by_id
from scripts import benchmark_memmap


class MemmapBenchmarkTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.source = self.root / "private-source.npy"
        self.values = np.random.default_rng(42).integers(20, 50, (48, 3, 5), dtype="<u2")
        np.save(self.source, self.values)

    def test_generic_npy_reads_every_byte_and_retains_standard_archives(self):
        out = self.root / "output"
        with patch.object(mapped_screening, "prepare", wraps=prepare) as call:
            data = benchmark_memmap.measure(self.source, "c5", out, origin=(19, 21))
        self.assertNotIn("workers", call.call_args.kwargs)
        self.assertEqual(data["pixel_sha256"], hashlib.sha256(self.values.tobytes()).hexdigest())
        self.assertEqual(data["raw_sha256"], digest(self.source))
        self.assertEqual(data["payload_bytes"], self.values.nbytes)
        self.assertEqual((data["frames"], data["pixels"], data["origin"]), (48, 15, [19, 21]))
        self.assertEqual(data["layout"], "frames-first")
        self.assertIsNone(data["ordered_frame_manifest_sha256"])
        self.assertAlmostEqual(data["input_s"], data["open_s"] + data["read_s"])
        self.assertGreaterEqual(data["prepare_s"], data["verify_inputs_s"])
        self.assertEqual(set(data["artifact_sha256"]), {"all_hist.npz", "hist.npz", "screen.npz"})
        for name, sha in data["artifact_sha256"].items():
            self.assertEqual(digest(out / "prepared" / name), sha)
        with self.assertRaises(FileExistsError):
            mapped_screening.measure(self.source, "c5", out)

    def _paper(self):
        paper = self.root / "private-acquisition"
        paper.mkdir()
        values = np.random.default_rng(7).integers(10, 30, (5, 256, 256), dtype="<u2")
        np.save(paper / "raw.npy", values)
        manifest = paper / "frames.jsonl"
        manifest.write_text("".join(json.dumps(dict(index=i, name=f"private-{i}.fits")) + "\n"
                                    for i in range(len(values))))
        meta = dict(sensor="c4", shape_fyx=values.shape, active_origin_yx=[0, 0],
                    dtype=values.dtype.str, source_acquisition=paper.name,
                    frames_sha256=digest(manifest), raw_npy_sha256=digest(paper / "raw.npy"))
        (paper / "tile.json").write_text(json.dumps(meta))
        return paper, values

    def test_frames_last_hashes_storage_order_and_matches_identical_paper_pixels(self):
        paper, values = self._paper()
        path = self.root / "private-sequence_1q1b.npy"
        storage = values.transpose(1, 2, 0).copy()
        np.save(path, storage)
        with patch.dict(PAPER_TILES, {"c4": (len(values), (0, 0))}):
            first = mapped_screening.measure(paper, "c4", self.root / "first")
            last = mapped_screening.measure(path, "c4", self.root / "last")
        self.assertEqual(first["ordered_frame_manifest_sha256"], digest(paper / "frames.jsonl"))
        self.assertEqual(first["source_metadata_sha256"], digest(paper / "tile.json"))
        self.assertEqual(first["pixel_sha256"], hashlib.sha256(values.tobytes()).hexdigest())
        self.assertEqual(last["pixel_sha256"], hashlib.sha256(storage.tobytes()).hexdigest())
        self.assertEqual(last["layout"], "frames-last")
        self.assertEqual(last["shape"], list(values.shape))
        self.assertEqual(last["artifact_sha256"], first["artifact_sha256"])
        self.assertNotIn("private-", json.dumps([first, last]))
        for saved in self.root.glob("*/prepared/metadata.json"):
            self.assertNotIn("private-", saved.read_text())
            self.assertNotIn(str(self.root), saved.read_text())

    def test_paper_rejects_modified_and_misordered_manifests(self):
        paper, values = self._paper()
        manifest = paper / "frames.jsonl"
        manifest.write_text(manifest.read_text().replace("private-1", "renamed"))
        with patch.dict(PAPER_TILES, {"c4": (len(values), (0, 0))}), self.assertRaisesRegex(ValueError, "digest"):
            mapped_screening.measure(paper, "c4", self.root / "modified")
        manifest.write_text("".join(reversed(manifest.read_text().splitlines(keepends=True))))
        with self.assertRaisesRegex(ValueError, "order"):
            mapped_screening.measure(paper, "c4", self.root / "misordered")
        (paper / "raw.npy").unlink()
        with self.assertRaisesRegex(ValueError, "restored"):
            mapped_screening.measure(paper, "c4", self.root / "missing")

    def test_parallel_worker_count_is_forwarded_and_source_drift_fails(self):
        def one_block(*args, workers, **kwargs):
            self.assertEqual(workers, 3)
            return {**prepare(*args, **kwargs), "workers": 1}

        with patch.object(mapped_screening, "prepare", one_block):
            data = mapped_screening.measure(self.source, "c4", self.root / "single-block", workers=3)
        self.assertEqual((data["requested_workers"], data["workers"]), (3, 1))

        def replace_input(*args, workers, **kwargs):
            self.assertEqual(workers, 3)
            result = prepare(*args, **kwargs)
            np.save(self.source, self.values[:-1])
            return result

        with patch.object(mapped_screening, "prepare", replace_input), self.assertRaisesRegex(ValueError, "changed"):
            mapped_screening.measure(self.source, "c4", self.root / "output", workers=3)

    def test_default_tracks_the_grant_without_launching_extra_processes(self):
        config = Config(self.root / "configuration", {"RESULTS_ROOT": str(self.root)})
        with (patch.object(Config, "load", return_value=config),
              patch.object(Config, "require_allocation"),
              patch.object(mapped_screening, "allocation", return_value=8),
              patch.object(mapped_screening, "track", side_effect=RuntimeError("stop")) as start):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                benchmark_memmap.main([str(self.source), "auto", "--sensor", "c4"])
            self.assertEqual(start.call_args.kwargs["workers"], 8)

    def test_direct_screen_checks_budget_and_destination_before_creating_output(self):
        root = self.root / "results"
        config = Config(self.root / "config", {"SCHEDULER": "pbs", "RESULTS_ROOT": str(root)})
        with patch.dict(os.environ, {"PBS_JOBID": "1", "PBS_NCPUS": "1"}, clear=True), \
                patch.object(Config, "load", return_value=config):
            with self.assertRaisesRegex(ValueError, "budget"):
                mapped_screening.screen(self.source, "c4", root / "run", workers=2)
            with self.assertRaisesRegex(ValueError, "RESULTS_ROOT"):
                mapped_screening.screen(self.source, "c4", self.root / "outside", workers=1)
        self.assertFalse(root.exists())
        self.assertFalse((self.root / "outside").exists())

    def test_cli_writes_linked_path_free_receipts_and_respects_the_grant(self):
        config = Config(self.root / "config", {"SCHEDULER": "pbs", "RESULTS_ROOT": str(self.root)})
        commit = "a" * 40
        environment = dict(PBS_JOBID="1", PBS_NCPUS="1", RTN_EXPERIMENT_ID=uuid7(),
                           RTN_JOB_ID=uuid7(), RTN_SUBMITTED_COMMIT=commit)
        args = [str(self.source), "run", "--sensor", "c4", "--origin", "2", "7"]
        with patch.dict(os.environ, environment, clear=True), patch.object(Config, "load", return_value=config), \
                patch("sys.stderr", new_callable=io.StringIO) as log, \
                patch("rtn.tracking.revision", return_value=dict(commit=commit, source_dirty=False)):
            with self.assertRaisesRegex(ValueError, "budget"):
                benchmark_memmap.main([*args, "--workers", "2"])
            benchmark_memmap.main(args)
            with self.assertRaises(FileExistsError):
                benchmark_memmap.main(args)
            os.environ["RTN_SUBMITTED_COMMIT"] = "b" * 40
            with self.assertRaisesRegex(RuntimeError, "checkout"):
                benchmark_memmap.main([str(self.source), "drift", "--sensor", "c4"])
            with self.assertRaises(SystemExit):
                benchmark_memmap.main([*args, "--invalid", str(self.source)])
        self.assertNotIn(str(self.root), log.getvalue())
        failed, = read(self.root / "drift" / "processing.jsonl")
        self.assertEqual((failed["status"], failed["end_reason"]), ("failed", "source-drift"))
        output = self.root / "run"
        row, = read(output / "processing.jsonl")
        validate_row(row)
        result = read_json(output / "measurement.json")
        self.assertEqual(result["origin"], [2, 7])
        self.assertEqual(public_ids(row), public_ids(result))
        self.assertEqual((row["status"], row["images_read"], row["gpus_used"]), ("completed", 0, 0))
        for key in ("frames", "pixels", "candidates", "input_s", "prepare_s", "commit"):
            self.assertEqual(row[key], result[key])
        for role, name in (("measurement", "measurement.json"), ("prepared", "prepared")):
            self.assertTrue((by_id(config, row["run_id"]) / role).samefile(output / name))
        self.assertNotIn(str(self.root), json.dumps([row, result]))
        self.assertNotIn(self.source.name, json.dumps([row, result]))
