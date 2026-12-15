"""Synthetic archive and resource checks for bounded preparation."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from codes.modular import compare_data
from codes.modular.anderson_darling import DitheredAD
from codes.modular.compare_data import digest, prepare


class OrderedClassifier:
    name = "ordered"

    def start(self, n_frames):
        self.owner = threading.get_ident()
        self.lengths = []
        return self

    def classify(self, traces, valid):
        assert threading.get_ident() == self.owner
        assert not traces.flags.writeable and not valid.flags.writeable
        self.lengths.append(len(valid))
        return np.full(len(valid), len(self.lengths)), valid

    def metadata(self):
        return {"lengths": self.lengths}


class ParallelPreparationTests(unittest.TestCase):
    def test_exact_archives_across_ranges_and_layouts(self):
        frames = np.random.default_rng(108).normal(100, 4, (129, 5, 5)).round()
        pixels = frames.reshape(129, -1)
        pixels[:, 1] = 100 + 11 * (np.arange(129) % 5 == 0)
        pixels[5, [0, 7, 15, 24]] = np.nan
        pixels[-1, 21] = 5000
        for layout, scale, force in [("frames-first", "pixel", False), ("frames-last", "tile", True)]:
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                raw = root / "raw.npy"
                np.save(raw, frames if layout == "frames-first" else frames.transpose(1, 2, 0).copy())
                original = digest(raw)
                options = dict(allow_nonpaper=True, raw_layout=layout, force_all=force, clip_scale=scale,
                               origin_yx=(5, 11), classifier=DitheredAD(dither_seed=23, significance_level=5))
                serial = prepare(raw, "c4", root / "serial", block_pixels=5, **options)
                with patch.object(compare_data, "ThreadPoolExecutor", wraps=compare_data.ThreadPoolExecutor) as pool:
                    parallel = prepare(raw, "c4", root / "parallel", block_pixels=4, workers=3, **options)
                self.assertEqual(digest(raw), original)
                self.assertEqual(parallel["artifact_sha256"], serial["artifact_sha256"])
                self.assertEqual(parallel["classifier"], serial["classifier"])
                self.assertEqual(parallel["invalid_trace_count"], 4)
                self.assertEqual(parallel["tile_clip_width_adu"], serial["tile_clip_width_adu"])
                self.assertEqual(parallel["requested_workers"], 3)
                budget = compare_data.allocation() if compare_data.active_scheduler() else compare_data.cpu_capacity()
                self.assertEqual(parallel["workers"], min(budget, 3))
                if budget > 1:
                    self.assertEqual(pool.call_count, 2 if scale == "tile" else 1)
                    for call in pool.call_args_list:
                        self.assertEqual(call.kwargs["max_workers"], parallel["workers"] - 1)
                    self.assertEqual(len(parallel["component_worker_seconds"]), parallel["workers"])
                    self.assertEqual(parallel["component_wall_seconds"]["parallel_screen_and_bin"],
                                     parallel["resources"]["stages"]["screen_and_bin"]["wall_seconds"])

    def test_all_invalid_preserves_empty_histograms_even_with_force_all(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            raw = root / "raw.npy"
            np.save(raw, np.full((9, 1, 7), np.nan))
            options = dict(allow_nonpaper=True, force_all=True, block_pixels=2)
            serial = prepare(raw, "c5", root / "serial", **options)
            parallel = prepare(raw, "c5", root / "parallel", workers=2, **options)
            self.assertEqual(parallel["candidate_count"], 0)
            self.assertEqual(serial["artifact_sha256"], parallel["artifact_sha256"])
            with np.load(root / "parallel" / "all_hist.npz") as hist:
                np.testing.assert_array_equal(hist["offsets"], np.zeros(8, dtype=np.int64))
                self.assertEqual(hist["counts"].size, 0)
            with np.load(root / "parallel" / "hist.npz") as hist:
                np.testing.assert_array_equal(hist["offsets"], [0])
                self.assertEqual(hist["test_counts"].size, 0)

    def test_custom_and_unseeded_classifiers_keep_one_ordered_stream(self):
        with tempfile.TemporaryDirectory() as work, patch.object(compare_data, "ThreadPoolExecutor") as pool:
            root = Path(work)
            raw = root / "raw.npy"
            np.save(raw, np.arange(60, dtype=np.int16).reshape(10, 2, 3))
            for classifier in (OrderedClassifier(), DitheredAD(dither_seed=None)):
                meta = prepare(raw, "c5", root / classifier.name, classifier=classifier, allow_nonpaper=True,
                               block_pixels=4, clip_scale="tile", workers=3)
                self.assertEqual(meta["workers"], 1)
                if isinstance(classifier, OrderedClassifier):
                    self.assertEqual(meta["classifier"]["parameters"]["lengths"], [4, 2])
            pool.assert_not_called()

    def test_cap_by_allocation_and_number_of_blocks(self):
        with patch.object(compare_data, "active_scheduler", return_value="pbs"), \
                patch.object(compare_data, "allocation", return_value=2):
            parts = compare_data._block_ranges(17, 3, 5, DitheredAD())
            self.assertEqual(len(parts), 2)
            self.assertEqual([start for part in parts for start in part], list(range(0, 17, 3)))
            self.assertEqual(len(compare_data._block_ranges(3, 3, 5, DitheredAD())), 1)

    def test_bad_budget_and_worker_failure_leave_no_completion_record(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            raw, out = root / "raw.npy", root / "out"
            np.save(raw, np.array([[[0, 0]], [[0, 70000]]], dtype=np.int32))
            for budget in (0, -1, 1.5, True):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    prepare(raw, "c4", out, workers=budget, allow_nonpaper=True)
            with self.assertRaisesRegex(ValueError, "Histogram exceeds"):
                prepare(raw, "c4", out, block_pixels=1, workers=2, allow_nonpaper=True)
            self.assertFalse((out / "metadata.json").exists())
