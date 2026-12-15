"""Exercise refinement checkpoint reuse with small synthetic batches."""

from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from codes.modular import refine
from codes.modular.compare_data import save_npz
from codes.modular.science import _read_archive


class RefinementReuseTests(unittest.TestCase):
    def test_out_of_order_scans_match_disk_resume_byte_for_byte(self):
        groups = [np.array([3, 1]), np.array([4, 0]), np.array([2])]

        def scan(rows):
            selected = rows[rows % 2 == 0]
            result = {"rows": selected}
            if len(selected):
                result["starts"] = np.column_stack((selected, -selected))
            result.update(scan_rows=rows, scan_cost=rows * 0.5)
            return result

        def submit(function, *args):
            future = Future()
            future.set_result(function(*args))
            return future

        def newest_first(pending, **kwargs):
            return [next(reversed(pending))], ()

        pool = Mock(submit=submit)
        with TemporaryDirectory() as work:
            out = Path(work)
            with patch.object(refine, "wait", newest_first), patch.object(refine, "_read_archive") as read:
                fresh = refine._run_chunks(groups, out, lambda rows: (scan, (rows,)), pool, 2, "scan", scanned=True)
                read.assert_not_called()
            with patch.object(refine, "_read_archive", wraps=_read_archive) as read:
                resume = refine._run_chunks(groups, out, self.fail, None, 1, "resume", scanned=True)
                self.assertEqual(read.call_count, len(groups))
            np.testing.assert_array_equal(fresh["scan_rows"], np.arange(5))
            np.testing.assert_array_equal(fresh["rows"], [0, 2, 4])
            np.testing.assert_array_equal(fresh["starts"], [[0, 0], [2, -2], [4, -4]])
            for name, result in (("fresh.npz", fresh), ("resume.npz", resume)):
                save_npz(out / name, result)
            self.assertEqual((out / "fresh.npz").read_bytes(), (out / "resume.npz").read_bytes())

    def test_partial_resume_and_budget_spill_keep_reused_buffer_snapshots(self):
        groups = [np.array([row], dtype=np.int64) for row in (3, 1, 0, 2)]
        scratch = np.empty(8, dtype=np.int64)

        def score(rows):
            scratch[0] = rows[0] * 10
            return {"rows": rows, "score": scratch[:1]}

        with TemporaryDirectory() as work:
            out = Path(work)
            save_npz(out / "000000.npz", score(groups[0]), compressed=False)
            schedule = Mock(side_effect=lambda rows: (score, (rows,)))
            # Retain exactly two fresh blocks, each with two int64 elements.
            with patch.object(refine, "_CHUNK_CACHE_BYTES", 32), patch.object(
                refine, "_read_archive", wraps=_read_archive
            ) as read:
                result = refine._run_chunks(groups, out, schedule, None, 1, "score", scanned=False)
            self.assertEqual(schedule.call_count, 3)
            self.assertEqual(read.call_args_list, [call(out, "000000.npz"), call(out, "000003.npz")])
            np.testing.assert_array_equal(result["score"], [0, 10, 20, 30])

    def test_rejects_mismatched_fresh_and_saved_rows(self):
        groups = [np.array([0, 1])]
        for scanned in (False, True):
            invalid = {"rows": np.array([2])}
            if scanned:
                invalid["scan_rows"] = groups[0]
            with self.subTest(scanned=scanned), TemporaryDirectory() as work:
                out = Path(work)
                path = out / "000000.npz"
                with self.assertRaisesRegex(ValueError, "saved batch"):
                    refine._run_chunks(groups, out, lambda rows: (dict, (invalid,)), None, 1, "bad", scanned=scanned)
                self.assertFalse(path.exists())
                save_npz(path, invalid, compressed=False)
                with self.assertRaisesRegex(ValueError, "saved batch"):
                    refine._run_chunks(groups, out, self.fail, None, 1, "bad", scanned=scanned)

    def test_only_complete_pickle_free_checkpoints_are_published(self):
        groups = [np.array([0])]

        def partial_write(file, **arrays):
            file.write(b"incomplete")
            raise OSError("interrupted")

        def schedule(rows):
            return dict, ({"rows": rows},)

        with TemporaryDirectory() as work:
            out = Path(work)
            invalid = {"rows": groups[0], "payload": np.array([None], dtype=object)}
            with self.assertRaisesRegex(ValueError, "object arrays"):
                refine._run_chunks(groups, out, lambda rows: (dict, (invalid,)), None, 1, "bad", scanned=False)
            with patch.object(np, "savez", partial_write), self.assertRaisesRegex(OSError, "interrupted"):
                refine._run_chunks(groups, out, schedule, None, 1, "score", scanned=False)
            self.assertEqual(list(out.iterdir()), [])
            result = refine._run_chunks(groups, out, schedule, None, 1, "retry", scanned=False)
            np.testing.assert_array_equal(result["rows"], [0])

    def test_pool_sizes_and_accounting_follow_stage_scope(self):
        base = {"g1_params": np.zeros((1, 2)), "g3_params": np.zeros((1, 5)), "g3_weighted_sse": np.ones(1)}
        selector = SimpleNamespace(name="test", families=(3,))

        @contextmanager
        def borrow(size):
            events.append(size)
            yield pool if size else None
            events.append("released")

        for backend, study, workers, size in (("cpu", True, 3, 3), ("cpu", False, 3, 2),
                                              ("adam", True, 3, 2), ("cpu", True, 1, 0)):
            with self.subTest(backend=backend, study=study, workers=workers):
                events, pool = [], object()
                meta = {"backend": backend, "fit_families": [1, 3]}
                if study:
                    meta["execution"] = {}
                config = {"workers": workers, "batch_size": 1}
                with (
                    patch.object(refine, "fit_pool", borrow),
                    patch.object(refine, "_worker_setup") as setup,
                    patch.object(refine, "_run_selector", return_value={"rows": np.empty(0, int)}) as run,
                ):
                    refine._apply(base, {}, None, [np.array([0])], [selector], {"test": 1},
                                  config, meta, Path("."), SimpleNamespace(mark=events.append))
                self.assertIs(run.call_args.args[-3], pool if size else None)
                self.assertEqual(setup.call_count, int(size == 0 and backend == "cpu"))
                expected = [size, "g3_test", "released"]
                if size:
                    expected.append("cpu_worker_accounting")
                self.assertEqual(events, expected)
