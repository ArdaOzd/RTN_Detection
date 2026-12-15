"""Verify prepared archive reuse without fitting real data."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from codes.modular import archive_cache
from codes.modular.archive_cache import read_prepared, reuse_prepared
from codes.modular.compare import fit
from codes.modular.compare_data import digest, prepare, save_npz
from codes.modular.refine import refine
from codes.modular.selection import RefitSelection


class ArchiveCacheTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        coords = np.asfortranarray([[0, 0], [1, 1]], dtype=np.int32)
        save_npz(self.root / "screen.npz", {
            "coords": coords, "sensor_coords": coords + 256, "split": np.array([0, 1], np.uint8),
            "centered_median": np.zeros((2, 2)), "unused": np.ones(2),
        })
        self.source = self._write_hist(1)

    def _write_hist(self, value):
        save_npz(self.root / "hist.npz", {"counts": np.array([value, 2], dtype=np.uint32)})
        return {"artifact_sha256": {name: digest(self.root / name) for name in ("screen.npz", "hist.npz")}}

    def test_fit_refine_and_repeat_decode_once_and_match_uncached(self):
        raw, prepared = self.root / "raw.npy", self.root / "prepared"
        stack = np.random.default_rng(42).normal(200, 4, (100, 1, 2)).round()
        stack[::3] += 30
        np.save(raw, stack)
        prepare(raw, "c4", prepared, allow_nonpaper=True, force_all=True)

        def run(name):
            output = self.root / name
            fit(prepared, "cpu", 3, output / "initial", backend_options={"max_nfev": 1})
            refine(prepared, output / "initial", RefitSelection(), output / "refined", scope="all")
            return [digest(output / path) for path in ("initial/fits.npz", "refined/fits.npz", "refined/trials.npz")]

        with patch.object(archive_cache, "np", wraps=np) as reader:
            expected = run("uncached")
            self.assertEqual(reader.load.call_count, 4)
            reader.reset_mock()
            with reuse_prepared():
                self.assertEqual(run("cached"), expected)
                self.assertEqual(run("repeat"), expected)
                self.assertEqual(reader.load.call_count, 2)

    def test_nested_runs_share_only_until_outer_exit(self):
        with patch.object(np, "load", wraps=np.load) as load:
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                with reuse_prepared():
                    screen, hist = read_prepared(self.root, self.source)
                    with reuse_prepared():
                        other_screen, other_hist = read_prepared(self.root, self.source)
                    self.assertTrue(np.shares_memory(screen["coords"], other_screen["coords"]))
                    self.assertTrue(np.shares_memory(hist["counts"], other_hist["counts"]))
                    self.assertEqual(load.call_count, 2)
                    raise RuntimeError("aborted")
            read_prepared(self.root, self.source)
            read_prepared(self.root, self.source)
            with reuse_prepared():
                read_prepared(self.root, self.source)
            self.assertEqual(load.call_count, 8)

    def test_callers_cannot_change_cached_values_shapes_or_keys(self):
        with reuse_prepared():
            screen, hist = read_prepared(self.root, self.source)
            self.assertNotIn("unused", screen)
            for array in (screen["coords"], hist["counts"]):
                with self.assertRaises(ValueError):
                    array[...] = 0
                with self.assertRaises(ValueError):
                    array.setflags(write=True)
            hist["counts"].shape = (1, 2)
            screen.clear()
            screen, hist = read_prepared(self.root, self.source)
            np.testing.assert_array_equal(screen["coords"], [[0, 0], [1, 1]])
            np.testing.assert_array_equal(hist["counts"], [1, 2])

    def test_every_hit_rechecks_bytes_and_new_digests_load_new_values(self):
        with reuse_prepared():
            read_prepared(self.root, self.source)
            changed = self._write_hist(3)
            with self.assertRaisesRegex(ValueError, "changed histogram"):
                read_prepared(self.root, self.source, error="changed histogram")
            _, hist = read_prepared(self.root, changed)
            np.testing.assert_array_equal(hist["counts"], [3, 2])
            (self.root / "screen.npz").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "digest"):
                read_prepared(self.root, changed)

    def test_bad_digest_rejected_before_decode_and_objects_never_unpickled(self):
        screen = self.root / "screen.npz"
        save_npz(screen, {"coords": np.array([None], dtype=object)})
        with reuse_prepared():
            with self.assertRaisesRegex(ValueError, "digest"):
                read_prepared(self.root, self.source)
            self.source["artifact_sha256"]["screen.npz"] = digest(screen)
            with self.assertRaisesRegex(ValueError, "allow_pickle"):
                read_prepared(self.root, self.source)

    def test_eviction_and_oversized_archive_bypass(self):
        original = (self.root / "hist.npz").read_bytes()
        with reuse_prepared():
            screen, first = read_prepared(self.root, self.source)
            for value in (2, 3, 4):
                read_prepared(self.root, self._write_hist(value))
            (self.root / "hist.npz").write_bytes(original)
            again, last = read_prepared(self.root, self.source)
            self.assertTrue(np.shares_memory(screen["coords"], again["coords"]))
            self.assertFalse(np.shares_memory(first["counts"], last["counts"]))
        with patch.object(archive_cache, "_MAX_BYTES", 8), reuse_prepared():
            screen, first = read_prepared(self.root, self.source)
            again, last = read_prepared(self.root, self.source)
            self.assertFalse(np.shares_memory(screen["coords"], again["coords"]))
            self.assertTrue(np.shares_memory(first["counts"], last["counts"]))
