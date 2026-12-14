"""Synthetic checks for the replaceable preprocessing classifier."""

import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np

from codes.modular.anderson_darling import DitheredAD
from codes.modular.compare_data import digest, prepare, save_json
from rtn.screen import screen_traces


class RangeClassifier:
    name = "range"

    def start(self, n_frames):
        return RangeRun(n_frames)


class RangeRun:
    def __init__(self, n_frames):
        self.n_frames = n_frames
        self.blocks = []

    def classify(self, traces, valid):
        assert traces.shape == (len(valid), self.n_frames)
        assert traces.flags.c_contiguous
        assert not traces.flags.writeable
        assert not valid.flags.writeable
        self.blocks.append(len(traces))
        score = np.ptp(traces, axis=1)
        return score, (score > 4) | ~valid

    def metadata(self):
        return {"threshold": 4, "block_lengths": self.blocks}


class ClassifierTests(unittest.TestCase):
    def test_default_preserves_ad_scores_and_artifacts_across_blocks(self):
        stack = np.random.default_rng(42).normal(100, 4, (123, 2, 3)).round()
        stack[:, 0, 1] = 100 + 13 * (np.arange(123) % 10 < 3)
        stack[22, 0, 2] = np.nan
        stack[-1, 1, 1] = 10000
        center = np.median(stack, axis=0)
        width = 10 * np.std(stack, axis=0, ddof=1)
        centered = stack - center
        centered[np.abs(centered) > width] = 0
        valid = np.isfinite(stack).all(axis=0)
        expected, critical = screen_traces(centered.transpose(1, 2, 0), seed=314159)
        expected[~valid] = np.nan
        expected_mask = expected > critical[-1]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            raw = root / "raw.npy"
            np.save(raw, stack)
            first = prepare(raw, "c4", root / "first", allow_nonpaper=True, block_pixels=2)
            second = prepare(raw, "c4", root / "second", allow_nonpaper=True, block_pixels=5)
            self.assertEqual(first["artifact_sha256"], second["artifact_sha256"])
            self.assertEqual(first["ad_critical"], critical.tolist())
            self.assertEqual(first["ad_threshold"], critical[-1])
            self.assertEqual(first["dither_seed"], 314159)
            self.assertEqual(first["classifier"]["name"], "anderson_darling")
            self.assertEqual(first["ad_reject_count"], int(expected_mask.sum()))
            with np.load(root / "first" / "screen.npz") as screen:
                np.testing.assert_array_equal(screen["ad"], expected)
                np.testing.assert_array_equal(screen["ad_mask"], expected_mask)
                np.testing.assert_array_equal(screen["candidate_mask"], expected_mask)
                np.testing.assert_array_equal(screen["coords"], np.argwhere(expected_mask))

    def test_custom_ad_settings_and_legacy_seed(self):
        stack = np.arange(60, dtype=np.int16).reshape(20, 1, 3)
        ad = DitheredAD(dither_seed=27, significance_level=5.0)
        with self.assertRaises(FrozenInstanceError):
            ad.dither_seed = 1
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            raw = root / "raw.npy"
            np.save(raw, stack)
            custom = prepare(raw, "c4", root / "custom", allow_nonpaper=True, classifier=ad)
            default_level = prepare(raw, "c4", root / "legacy", allow_nonpaper=True, dither_seed=27)
            self.assertEqual(custom["dither_seed"], 27)
            self.assertEqual(custom["ad_threshold"], custom["ad_critical"][2])
            self.assertEqual(default_level["ad_threshold"], custom["ad_critical"][-1])
            self.assertEqual(custom["classifier"]["parameters"]["significance_level_percent"], 5.0)
            with np.load(root / "custom" / "screen.npz") as chosen, np.load(root / "legacy" / "screen.npz") as legacy:
                np.testing.assert_array_equal(chosen["ad"], legacy["ad"])
                np.testing.assert_array_equal(chosen["ad_mask"], chosen["ad"] > custom["ad_threshold"])
            with self.assertRaisesRegex(ValueError, "significance level"):
                prepare(raw, "c4", root / "bad-level", allow_nonpaper=True,
                        classifier=DitheredAD(significance_level=3))

    def test_alternative_screen_uses_its_own_metadata_and_preserves_input_counts(self):
        stack = np.array([[[0.0, 0.0, np.nan, 0.0]], [[6.0, 1.0, 9.0, 8.0]], [[0.0, 1.0, 0.0, 3.0]]])
        classifier = RangeClassifier()
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            raw = root / "raw.npy"
            np.save(raw, stack)
            options = dict(allow_nonpaper=True, classifier=classifier, block_pixels=3, origin_yx=(21, 33))
            result = prepare(raw, "c5", root / "alternative", **options)
            forced = prepare(raw, "c5", root / "forced", force_all=True, **options)
            self.assertEqual(result["candidate_count"], 2)
            self.assertEqual(forced["candidate_count"], 3)
            self.assertEqual(result["classifier"], forced["classifier"])
            self.assertEqual(result["classifier"], dict(name="range", parameters={"threshold": 4, "block_lengths": [3, 1]},
                                                        mask_key="screen_mask", score_key="screen_score", selected_count=2))
            self.assertTrue({"ad_critical", "ad_threshold", "ad_reject_count", "dither_seed"}.isdisjoint(result))
            with np.load(root / "alternative" / "screen.npz") as screen:
                self.assertTrue({"ad", "ad_mask"}.isdisjoint(screen.files))
                np.testing.assert_array_equal(screen["screen_score"], [[6, 1, np.nan, 8]])
                np.testing.assert_array_equal(screen["candidate_mask"], [[True, False, False, True]])
                np.testing.assert_array_equal(screen["sensor_coords"], [[21, 33], [21, 36]])
            with np.load(root / "alternative" / "hist.npz") as hist:
                np.testing.assert_array_equal(hist["counts"], hist["train_counts"] + hist["test_counts"])
                self.assertEqual(hist["counts"].sum(), 6)
            with np.load(root / "alternative" / "all_hist.npz") as hist:
                self.assertEqual(hist["counts"].sum(), 9)

    def test_float64_single_pixel_and_source_locations(self):
        stack = np.array([1.0, 4.0]).reshape(2, 1, 1)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            raw, manifest, input_meta = (root / name for name in ("raw.npy", "frames.txt", "input.json"))
            np.save(raw, stack)
            manifest.write_text("frame-0\nframe-1\n")
            save_json(input_meta, dict(sensor="c4", shape_fyx=[2, 1, 1], dtype=stack.dtype.str,
                                       active_origin_yx=[2, 3], raw_npy_sha256=digest(raw), frames_sha256=digest(manifest)))
            options = dict(allow_nonpaper=True, force_all=True, frame_manifest=manifest, source_metadata=input_meta)
            meta = prepare(raw, "c4", root / "prepared", origin_yx=(2, 3), record_paths=False, **options)
            self.assertEqual(meta["origin"], [2, 3])
            for key, path in [("raw", raw), ("ordered_frame_manifest", manifest), ("source_metadata", input_meta)]:
                self.assertIsNone(meta[key])
                self.assertEqual(meta[f"{key}_sha256"], digest(path))
            with np.load(root / "prepared" / "hist.npz") as hist:
                self.assertEqual(hist["counts"].sum(), 2)
            np.testing.assert_array_equal(np.load(raw), stack)
            with self.assertRaisesRegex(ValueError, "Ingest metadata"):
                prepare(raw, "c4", root / "conflict", origin_yx=(2, 4), **options)


if __name__ == "__main__":
    unittest.main()
