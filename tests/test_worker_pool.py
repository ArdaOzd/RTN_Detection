"""Fit worker lifetime, CPU limits and isolation across scopes."""

import multiprocessing
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from codes.modular import worker_pool
from codes.modular.worker_pool import fit_pool, reuse_fit_pool
from rtn.runtime import NATIVE_LIMITS


def _observe_worker():
    return (os.getpid(), multiprocessing.get_start_method(),
            all(os.environ.get(key) == "1" for key in NATIVE_LIMITS))


class WorkerPoolTests(unittest.TestCase):
    def test_spawned_worker_is_reused_and_parent_caps_are_restored(self):
        with patch.dict(os.environ, dict.fromkeys(NATIVE_LIMITS, "7")):
            with reuse_fit_pool():
                with fit_pool(1) as first:
                    pid, method, capped = first.submit(_observe_worker).result(timeout=30)
                self.assertNotEqual(pid, os.getpid())
                self.assertEqual(method, "spawn")
                self.assertTrue(capped)
                self.assertTrue(all(os.environ[key] == "7" for key in NATIVE_LIMITS))
                with reuse_fit_pool(), fit_pool(1) as second:
                    self.assertIs(second, first)
                    self.assertEqual(second.submit(os.getpid).result(timeout=30), pid)
                with fit_pool(1) as third:
                    self.assertIs(third, first)
            with self.assertRaises(RuntimeError):
                first.submit(os.getpid)
            self.assertTrue(all(os.environ[key] == "7" for key in NATIVE_LIMITS))

    def test_serial_and_standalone_lifetimes(self):
        with patch.object(worker_pool, "ProcessPoolExecutor") as executor:
            with fit_pool(0) as pool:
                self.assertIsNone(pool)
            with self.assertRaises(ValueError), fit_pool(-1):
                self.fail("negative size accepted")
            executor.assert_not_called()
            with fit_pool(2) as pool:
                self.assertEqual(executor.call_args.kwargs["max_workers"], 2)
                self.assertIs(executor.call_args.kwargs["initializer"], worker_pool._start_worker)
                self.assertEqual(executor.call_args.kwargs["initargs"][0].parties, 2)
                self.assertEqual(pool.submit.call_count, 2)
                pool.shutdown.assert_not_called()
            pool.shutdown.assert_called_once_with(wait=True, cancel_futures=True)

    def test_all_workers_started_before_the_first_fit_and_only_once(self):
        baseline = {p.pid for p in multiprocessing.active_children()}
        with reuse_fit_pool():
            with fit_pool(3):
                new = {p.pid for p in multiprocessing.active_children()} - baseline
                self.assertEqual(len(new), 3)
            with fit_pool(3) as pool:
                self.assertIn(pool.submit(os.getpid).result(timeout=15), new)
                self.assertEqual({p.pid for p in multiprocessing.active_children()} - baseline, new)
        self.assertFalse(new.intersection(p.pid for p in multiprocessing.active_children()))

    def test_startup_error_closes_pool_before_retry(self):
        failed, retry = Mock(), Mock()
        failed.submit.return_value.result.side_effect = TimeoutError
        with patch.object(worker_pool, "ProcessPoolExecutor", side_effect=[failed, retry]), reuse_fit_pool():
            with self.assertRaises(TimeoutError), fit_pool(2):
                self.fail("unready pool returned")
            failed.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
            with fit_pool(2) as pool:
                self.assertIs(pool, retry)

    def test_resize_waits_for_shutdown_and_rejects_conflicting_borrowers(self):
        first, second = Mock(), Mock()

        def create(*, max_workers, **kwargs):
            if max_workers == 2:
                return first
            first.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
            return second

        with patch.object(worker_pool, "ProcessPoolExecutor", side_effect=create), reuse_fit_pool():
            with fit_pool(2) as pool:
                with fit_pool(2) as nested:
                    self.assertIs(nested, pool)
                with self.assertRaisesRegex(RuntimeError, "resize"), fit_pool(1):
                    self.fail("resized a borrowed pool")
            first.shutdown.assert_not_called()
            with fit_pool(1) as replacement:
                self.assertIs(replacement, second)
        second.shutdown.assert_called_once_with(wait=True, cancel_futures=True)

    def test_caught_failure_discards_workers_and_outer_error_cleans_up(self):
        first, second = Mock(), Mock()
        with patch.object(worker_pool, "ProcessPoolExecutor", side_effect=[first, second]):
            with self.assertRaisesRegex(ValueError, "outer"), reuse_fit_pool():
                with self.assertRaisesRegex(ValueError, "fit"), fit_pool(1):
                    raise ValueError("fit")
                first.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
                with fit_pool(1) as replacement:
                    self.assertIs(replacement, second)
                raise ValueError("outer")
        second.shutdown.assert_called_once_with(wait=True, cancel_futures=True)

    def test_another_thread_or_process_cannot_use_the_owners_pool(self):
        def borrow():
            with fit_pool(1) as pool:
                return pool

        owner, other_thread, child = Mock(), Mock(), Mock()
        with patch.object(worker_pool, "ProcessPoolExecutor", side_effect=[owner, other_thread, child]):
            with reuse_fit_pool():
                self.assertIs(borrow(), owner)
                with ThreadPoolExecutor(max_workers=1) as executor:
                    self.assertIs(executor.submit(borrow).result(timeout=10), other_thread)
                with patch.object(worker_pool, "os") as child_os:
                    child_os.getpid.return_value = os.getpid() + 1
                    self.assertIs(borrow(), child)
                self.assertIs(borrow(), owner)
                owner.shutdown.assert_not_called()
        for pool in (owner, other_thread, child):
            pool.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
