"""Synthetic paper blocks for the train-only noise comparison."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from codes.modular import noise_inputs
from codes.modular.compare_data import PAPER_TILES, digest, frame_holdout, prepare, save_json, save_npz
from rtn.screen import screen_traces


class NoiseInputTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        # Two pilot pixels cross the AD cutoff if the dither stream restarts at row 2.
        self.stack = np.random.default_rng(27).normal(100, 3, (250, 8, 8)).round().astype("<u2")
        self.test = frame_holdout(len(self.stack))
        # Training median 100.5, with a large spike in each split.
        self.stack[~self.test, 2, 0] = [100] * 100 + [101] * 99 + [10000]
        self.stack[self.test, 2, 0] = [100] * 49 + [65535]
        # Unseen values at +/-10 survive and those at +/-11 are replaced.
        self.stack[~self.test, 2, 1] = [99, 101] * 100
        self.stack[self.test, 2, 1] = [90, 110, 89, 111] + [100] * 46
        self.stack[~self.test, 2, 2] = 100
        self.stack[self.test, 2, 2] = 105

    def fixture(self, camera="c4", name="first"):
        root = self.root / name
        root.mkdir()
        raw, manifest, prepared = root / "raw.npy", root / "frames.jsonl", root / "prepared"
        np.save(raw, self.stack)
        manifest.write_text("".join(json.dumps({"index": i}) + "\n" for i in range(len(self.stack))))
        meta = prepare(raw, camera, prepared, frame_manifest=manifest, allow_nonpaper=True,
                       origin_yx=PAPER_TILES[camera][1])
        ref = replace(
            noise_inputs._PAPER[camera], shape=self.stack.shape, test_frames=int(self.test.sum()),
            reject_count=meta["ad_reject_count"], threshold=meta["ad_threshold"],
            raw_sha256=meta["raw_sha256"], manifest_sha256=meta["ordered_frame_manifest_sha256"],
            screen_sha256=meta["artifact_sha256"]["screen.npz"],
        )
        self.enterContext(patch.dict(noise_inputs._PAPER, {camera: ref}))
        return camera, raw, prepared

    def test_pilot_reproduces_full_tile_in_both_groups_and_cameras(self):
        for camera in ("c4", "c5"):
            with self.subTest(camera=camera):
                args = self.fixture(camera, camera)
                full, meta = noise_inputs.load_inputs(*args, pilot=False)
                pilot, sample = noise_inputs.load_inputs(*args, pilot=True)
                np.testing.assert_array_equal(full["pixel"], np.arange(64))
                self.assertEqual(full["offsets"].dtype, np.int64)
                self.assertEqual(sample["row_range"], [2, 6])
                self.assertEqual(sample["train_ad"], meta["train_ad"])
                self.assertTrue(0 < sample["frozen_reject_count"] < 32)
                self.assertEqual(meta["origin"], list(PAPER_TILES[camera][1]))
                self.assertEqual((meta["train_frames"], meta["test_frames"]), (200, 50))
                self.assertNotIn(str(self.root), json.dumps(meta, allow_nan=False))
                self.assertEqual(meta["raw_sha256"], digest(args[1]))
                with np.load(args[2] / "screen.npz") as screen:
                    np.testing.assert_array_equal(full["reject"], screen["ad_mask"].ravel())
                for key in ("pixel", "reject", "train_reject", "clipped", "left"):
                    np.testing.assert_array_equal(pilot[key], full[key][16:48])
                offsets = full["offsets"][16:49]
                np.testing.assert_array_equal(pilot["offsets"], offsets - offsets[0])
                for key, total in (("train", 200), ("test", 50)):
                    np.testing.assert_array_equal(pilot[key], full[key][offsets[0]:offsets[-1]])
                    np.testing.assert_array_equal(np.add.reduceat(full[key], full["offsets"][:-1]), total)

    def test_training_ad_matches_independent_clipping_and_dither(self):
        data, meta = noise_inputs.load_inputs(*self.fixture(), pilot=False)
        training = self.stack[~self.test].astype(float)
        centered = training - np.median(training, axis=0)
        outside = np.abs(centered) > 10 * training.std(axis=0, ddof=1)
        centered[outside] = 0
        ad, critical = screen_traces(centered.transpose(1, 2, 0), seed=314159)
        np.testing.assert_array_equal(data["clipped"], outside.sum(axis=0).ravel())
        np.testing.assert_array_equal(data["train_reject"], ad.ravel() > critical[-1])
        self.assertEqual(meta["train_ad"]["threshold"], critical[-1])
        self.assertNotEqual(meta["train_ad"]["threshold"], meta["frozen_ad_threshold"])

    def test_half_ties_clipping_unseen_tails_and_zero_variance(self):
        data, _ = noise_inputs.load_inputs(*self.fixture(), pilot=True)
        np.testing.assert_array_equal(data["left"][:3], [-0.5, -10, 0])
        np.testing.assert_array_equal(data["offsets"][:4], [0, 2, 23, 24])
        np.testing.assert_array_equal(data["train"][:2], [100, 100])
        np.testing.assert_array_equal(data["test"][:2], [49, 1])
        np.testing.assert_array_equal(data["train"][2:23], np.bincount([9, 11], minlength=21) * 100)
        np.testing.assert_array_equal(data["test"][2:23], np.bincount([0, 20] + [10] * 48))
        self.assertEqual((data["train"][23], data["test"][23]), (200, 50))

    def test_changing_future_frames_never_changes_training_observations(self):
        before, _ = noise_inputs.load_inputs(*self.fixture(), pilot=False)
        self.stack[self.test] = 102
        after, _ = noise_inputs.load_inputs(*self.fixture(name="second"), pilot=False)
        for key in ("clipped", "train_reject"):
            np.testing.assert_array_equal(before[key], after[key])
        self.assertFalse(np.array_equal(before["left"], after["left"]))

        def occupied(data, i):
            low, high = data["offsets"][i:i + 2]
            counts = data["train"][low:high]
            bins = np.flatnonzero(counts)
            return dict(zip(data["left"][i] + bins, counts[bins], strict=True))

        for i in range(64):
            self.assertEqual(occupied(before, i), occupied(after, i))

    def test_rejects_bad_digests_metadata_and_shifted_frame_split(self):
        args = self.fixture()
        camera, raw, prepared = args
        for path in (raw, raw.with_name("frames.jsonl"), prepared / "screen.npz"):
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                noise_inputs.load_inputs(*args, pilot=True)
            path.write_bytes(original)
        metadata_path = prepared / "metadata.json"
        meta = json.loads(metadata_path.read_text())
        save_json(metadata_path, dict(meta, origin=[1, 1]))
        with self.assertRaisesRegex(ValueError, "origin"):
            noise_inputs.load_inputs(*args, pilot=True)
        path = prepared / "screen.npz"
        with np.load(path) as screen:
            arrays = dict(screen)
        arrays["frame_test_mask"] = np.roll(self.test, 1)
        save_npz(path, arrays)
        meta["artifact_sha256"]["screen.npz"] = digest(path)
        save_json(metadata_path, meta)
        with self.assertRaisesRegex(ValueError, "metadata mismatch for screen"):
            noise_inputs.load_inputs(*args, pilot=True)
        ref = replace(noise_inputs._PAPER[camera], screen_sha256=digest(path))
        with patch.dict(noise_inputs._PAPER, {camera: ref}), self.assertRaisesRegex(ValueError, "frame split"):
            noise_inputs.load_inputs(*args, pilot=True)


if __name__ == "__main__":
    unittest.main()
