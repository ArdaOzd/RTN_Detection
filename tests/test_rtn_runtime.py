"""Exercise RTN CPU limits and ordered fitting through the real process start."""

import multiprocessing
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from rtn import fit, runtime


def worker_observation():
    return [os.environ.get(name) for name in runtime.NATIVE_LIMITS], [pool['num_threads'] for pool in threadpool_info()]


class ResourceLimitsTests(unittest.TestCase):
    def test_explicit_and_default_total_budgets_reserve_coordinator_and_headroom(self):
        with (patch.dict(os.environ, {}, clear=True), patch.object(runtime, '_quota_limits', return_value=()),
              patch.object(runtime.os, 'cpu_count', return_value=4),
              patch.object(runtime.os, 'sched_getaffinity', create=True, return_value=set(range(4)))):
            self.assertEqual(runtime.fit_worker_count(), 2)
            with patch.dict(os.environ, {'PBS_NCPUS': '4', 'MAX_THREADS': '6'}):
                self.assertEqual(runtime.fit_worker_count(), 3)
                self.assertEqual(runtime.fit_worker_count(2), 1)
            with self.assertRaisesRegex(ValueError, 'MAX_THREADS'):
                runtime.fit_worker_count(1.5)

    def test_active_affinity_and_local_multinode_pbs_slots_bound_the_processes(self):
        with tempfile.TemporaryDirectory() as work:
            slots = Path(work) / 'nodefile'
            slots.write_text('local.domain\n' * 3 + 'remote.domain\n' * 8)
            with (patch.dict(os.environ, {'PBS_NODEFILE': str(slots), 'PBS_NCPUS': '11'}, clear=True),
                  patch.object(socket, 'gethostname', return_value='LOCAL.example'),
                  patch.object(runtime.os, 'cpu_count', return_value=32),
                  patch.object(runtime.os, 'sched_getaffinity', create=True, return_value={0, 7, 8, 11}),
                  patch.object(runtime, '_quota_limits', return_value=())):
                self.assertEqual(runtime.fit_worker_count(12), 2)
            with (patch.dict(os.environ, {'PBS_NODEFILE': str(slots), 'PBS_NCPUS': '11'}, clear=True),
                  patch.object(socket, 'gethostname', return_value='unmatched')):
                self.assertEqual(runtime.fit_worker_count(12), 1)
            with (patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': '8'}, clear=True),
                  patch.object(runtime.os, 'cpu_count', return_value=32),
                  patch.object(runtime.os, 'sched_getaffinity', create=True, return_value={0, 7, 8}),
                  patch.object(runtime, '_quota_limits', return_value=())):
                self.assertEqual(runtime.fit_worker_count(12), 2)

    def test_nested_cgroup_v2_and_v1_limits_follow_process_membership(self):
        fixtures = ((2, '0::/job/run/tasks\n', 'cgroup2 cgroup rw', 'cpu.max', 'max 100000', '250000 100000'),
                    (1, '4:cpu,cpuacct:/job/run/tasks\n', 'cgroup cgroup rw,cpu,cpuacct', 'cpu.cfs_quota_us', '-1', '250000'))
        for version, membership, filesystem, quota, leaf, parent in fixtures:
            with self.subTest(version=version), tempfile.TemporaryDirectory() as work:
                proc = Path(work) / 'proc'
                proc.mkdir()
                mount = Path(work) / 'mounted'
                (mount / 'run' / 'tasks').mkdir(parents=True)
                (proc / 'cgroup').write_text(membership)
                (proc / 'mountinfo').write_text(f'31 24 0:27 /job {mount} rw - {filesystem}\n')
                (mount / 'run' / 'tasks' / quota).write_text(leaf)
                (mount / 'run' / quota).write_text(parent)
                (mount / quota).write_text('600000 100000' if version == 2 else '600000')
                if version == 1:
                    (mount / 'cpu.cfs_period_us').write_text('100000')
                    (mount / 'run' / 'cpu.cfs_period_us').write_text('100000')
                    (mount / 'run' / 'tasks' / 'cpu.cfs_period_us').write_text('100000')
                self.assertEqual(list(runtime._quota_limits(proc)), [2, 6])

    def test_fit_import_and_serial_limits_restore_state(self):
        env = os.environ.copy()
        env.update(dict.fromkeys(runtime.NATIVE_LIMITS, '7'))
        code = ('import os; from rtn import fit, runtime; '
                'assert all(os.environ[name] == "7" for name in runtime.NATIVE_LIMITS)')
        subprocess.run([sys.executable, '-c', code], check=True, env=env)
        with threadpool_limits(limits=5):
            before = threadpool_info()
            with self.assertRaisesRegex(ValueError, 'fit failed'):
                with runtime.single_native_thread():
                    self.assertTrue(all(pool['num_threads'] == 1 for pool in threadpool_info()))
                    raise ValueError('fit failed')
            self.assertEqual(threadpool_info(), before)

    def test_missing_limiter_fails_with_install_hint(self):
        with patch.dict(sys.modules, {'threadpoolctl': None}):
            with self.assertRaisesRegex(RuntimeError, 'pip install threadpoolctl'):
                with runtime.single_native_thread():
                    self.fail('fit ran without native runtime control')

    def test_spawn_mutations_restore_state_after_errors_and_serialize_threads(self):
        main = ModuleType('__main__')
        del main.__spec__
        started = threading.Event()
        entered = threading.Event()

        def also_spawn():
            started.set()
            with runtime.spawn_environment():
                entered.set()

        with patch.dict(sys.modules, {'__main__': main}), patch.dict(os.environ, {'OMP_NUM_THREADS': '7'}):
            with self.assertRaisesRegex(ValueError, 'startup failed'):
                with runtime.spawn_environment():
                    self.assertEqual(main.__spec__.name, '__main__')
                    self.assertEqual(os.environ['OMP_NUM_THREADS'], '1')
                    worker = threading.Thread(target=also_spawn)
                    worker.start()
                    self.assertTrue(started.wait(timeout=2))
                    self.assertFalse(entered.is_set())
                    raise ValueError('startup failed')
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertTrue(entered.is_set())
            self.assertFalse(hasattr(main, '__spec__'))
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '7')

    def test_spawned_native_threads_and_reused_fit_pool(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'traces.npy'
            traces = np.lib.format.open_memmap(path, mode='w+', dtype='float64', shape=(1, 4, 201))
            with patch.dict(os.environ, dict.fromkeys(runtime.NATIVE_LIMITS, '7')):
                with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'),
                                         initializer=fit._initialize_worker, initargs=(path,)) as pool:
                    with runtime.spawn_environment():
                        observed = pool.submit(worker_observation)
                    environment, backend_threads = observed.result(timeout=30)
                self.assertEqual(environment, ['1'] * len(runtime.NATIVE_LIMITS))
                self.assertTrue(all(threads == 1 for threads in backend_threads))
                self.assertTrue(all(os.environ[name] == '7' for name in runtime.NATIVE_LIMITS))

                with patch.object(fit, 'fit_worker_count', return_value=2):
                    stack = SimpleNamespace(filename=path, traces=traces)
                    coordinates = np.array([[0, 3], [0, 0], [0, 2], [0, 1]])
                    with fit.initial_fitter(stack, 'c4', batch_size=1) as collect:
                        traces[:] = 0
                        first, diagnostics = collect(coordinates)
                        self.assertEqual(diagnostics['constant_trace'], 4)
                        self.assertEqual(collect.workers, 2)
                        pool = collect.pool
                        rng = np.random.default_rng(42)
                        traces[:] = rng.normal(0, 4.5, traces.shape).round()
                        second, diagnostics = collect(coordinates)
                        self.assertIs(collect.pool, pool)
                        self.assertEqual([result['idx'] for result, _ in first], list(map(tuple, coordinates)))
                        self.assertEqual([result['idx'] for result, _ in second], list(map(tuple, coordinates)))
                        self.assertEqual([result['best_model'] for result, _ in first], ['failed'] * 4)
                        self.assertTrue(all(result['best_model'] != 'failed' for result, _ in second))

    def test_single_batch_uses_direct_serial_fitting(self):
        traces = np.zeros((1, 1, 3))
        with (patch.object(fit, 'fit_worker_count', return_value=3),
              patch.object(fit, 'ProcessPoolExecutor', side_effect=AssertionError('serial task spawned a pool'))):
            run = fit.fit_candidates(SimpleNamespace(traces=traces), np.array([[0, 0]]), 'c4', batch_size=8)
        self.assertEqual(run[-1], 1)
        self.assertEqual(run[0][0]['best_model'], 'failed')
