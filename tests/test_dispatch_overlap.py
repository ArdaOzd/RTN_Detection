"""Synthetic GPU dispatch with real case construction and host diagnostics."""

import os
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np

from codes.modular import solver_study as study


def _solve(method, case, options, *, score):
    n = len(case.x)
    return score(case, case.starts[:, 0], status=np.ones(n), converged=np.ones(n, bool),
                 nfev=np.ones(n), start_index=np.zeros(n), total_nfev=np.ones(n, np.int32))


class DispatchOverlapTests(unittest.TestCase):
    def setUp(self):
        widths = np.array([14, 11, 12, 14, 27, 21, 12])
        counts = np.arange(widths.sum(), dtype=np.uint32) % 13 + 1
        self.hist = dict(offsets=np.r_[0, widths.cumsum()], left_center=-widths // 2,
                         counts=counts, train_counts=counts // 2, test_counts=counts - counts // 2)
        self.chosen = np.array([0, 2, 3, 5, 6])
        self.lengths = widths[self.chosen]
        self.medians = np.arange(len(self.chosen)) / 10
        self.usage = Mock()
        torch = Mock(__version__="test")
        torch.cuda.device_count.return_value = 1
        self.enterContext(patch.dict(sys.modules, torch=torch))
        # Threads let these tests coordinate diagnostic workers with events.
        self.enterContext(patch.object(study, "fit_pool", side_effect=lambda n:
                                       ThreadPoolExecutor(n) if n else nullcontext()))
        self.enterContext(patch("builtins.print"))

    def fit(self, lookahead=None, *, workers=3, split="all", solve=_solve, families=(1,)):
        self.dispatch = study.ParallelFits(lookahead=lookahead)
        config = dict(backend="trf", sensor="c4", workers=workers, batch_size=2,
                      backend_options={}, fit_split=split)
        with patch.object(study, "solve_gpu", solve):
            return self.dispatch.fit_all(self.hist, self.chosen, self.medians, self.lengths,
                                         families, config, self.usage)

    def test_exact_arrays_and_group_order_for_both_splits(self):
        for split in ("all", "train"):
            with self.subTest(split=split):
                expected = self.fit(False, split=split, families=(1, 3, 5))
                cases = []

                def solve(method, case, options, **kwargs):
                    self.assertIs(threading.current_thread(), threading.main_thread())
                    cases.append((case.family, case.x.shape))
                    return _solve(method, case, options, **kwargs)

                actual = self.fit(True, split=split, solve=solve, families=(1, 3, 5))
                self.assertTrue(self.dispatch.stats["gpu_lookahead"])
                self.assertEqual(cases, [(k, shape) for k in (1, 3, 5) for shape in ((1, 21), (2, 14), (2, 12))])
                for family, result in actual.items():
                    self.assertEqual(result.keys(), expected[family].keys())
                    np.testing.assert_array_equal(result["params"][:, family - 1], self.medians)
                    for key, value in result.items():
                        self.assertEqual(value.dtype, expected[family][key].dtype)
                        np.testing.assert_array_equal(value, expected[family][key])

    def test_one_group_ahead_and_family_barrier(self):
        solving = threading.Event()
        prepared = threading.Event()
        diagnostics = []
        build_case, score = study.build_case, study._diagnostics

        def build(*args):
            case = build_case(*args)
            if case.family == 1 and case.x.shape[1] == 14:
                self.assertTrue(solving.wait(5))
                prepared.set()
            if case.family == 3:
                self.assertEqual(diagnostics.count(1), 3)
            return case

        def solve(method, case, options, **kwargs):
            if case.family == 1 and case.x.shape[1] == 21:
                solving.set()
                self.assertTrue(prepared.wait(5))
                self.assertEqual(pack.call_count, 2)
            return _solve(method, case, options, **kwargs)

        def diagnose(case, *args):
            result = score(case, *args)
            diagnostics.append(case.family)
            return result

        with (patch.object(study, "build_case", build), patch.object(study, "_diagnostics", diagnose),
              patch.object(study.compare, "padded_histograms", wraps=study.compare.padded_histograms) as pack):
            self.fit(True, families=(1, 3), solve=solve)
        self.assertEqual(diagnostics, [1, 1, 1, 3, 3, 3])
        self.assertEqual(pack.call_count, 6)

    def test_disable_small_grants_and_single_group_use_no_preparation_thread(self):
        with patch.object(study, "ThreadPoolExecutor", side_effect=AssertionError):
            with patch.dict(os.environ, RTN_GPU_LOOKAHEAD="0"):
                self.fit()
                self.assertFalse(self.dispatch.stats["gpu_lookahead"])
            for workers in (1, 2):
                self.fit(True, workers=workers)
                self.assertFalse(self.dispatch.stats["gpu_lookahead"])
            self.chosen, self.medians, self.lengths = self.chosen[:1], self.medians[:1], self.lengths[:1]
            self.fit(True)
            self.assertFalse(self.dispatch.stats["gpu_lookahead"])

    def test_three_cpu_grant_waits_for_a_free_host_slot(self):
        release = threading.Event()
        build_case, score, wait = study.build_case, study._diagnostics, study.wait
        submissions = []

        def build(*args):
            case = build_case(*args)
            if case.x.shape[1] == 12:
                self.assertTrue(release.wait(5))
            return case

        def diagnose(case, *args):
            if case.x.shape[1] == 21:
                self.assertTrue(release.wait(5))
            return score(case, *args)

        class Diagnostics(ThreadPoolExecutor):
            def submit(self, fn, *args):
                submissions.append(release.is_set())
                return super().submit(fn, *args)

        def free_slot(futures, **kwargs):
            # The first diagnostic and third group's preparation are both
            # outstanding until the coordinator waits for a slot.
            release.set()
            return wait(futures, **kwargs)

        with (patch.object(study, "fit_pool", Diagnostics), patch.object(study, "build_case", build),
              patch.object(study, "_diagnostics", diagnose), patch.object(study, "wait", free_slot)):
            self.fit(True, workers=3)
        self.assertEqual(submissions, [False, True, True])

    def test_preparation_failure_joins_thread_and_stops_before_next_family(self):
        threads = []
        build_case = study.build_case

        def fail_second(*args):
            if threading.current_thread() is not threading.main_thread():
                threads.append(threading.current_thread())
                raise ValueError("invalid histogram")
            return build_case(*args)

        with patch.object(study, "build_case", fail_second), self.assertRaisesRegex(ValueError, "invalid histogram"):
            self.fit(True, families=(1, 3))
        self.assertEqual(len(threads), 1)
        self.assertFalse(threads[0].is_alive())
        self.usage.mark.assert_called_once_with("worker_accounting")


if __name__ == "__main__":
    unittest.main()
