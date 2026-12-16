"""Synthetic process trees and clocks for modular stage and run accounting."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from codes.modular import stage_resources as stages
from rtn import process_usage as metrics


@contextmanager
def linux_tree():
    with (TemporaryDirectory() as directory,
          patch.object(metrics, "_PROC", Path(directory)),
          patch.object(metrics.sys, "platform", "linux"),
          patch.object(metrics.os, "getpid", return_value=10),
          patch.object(metrics.os, "sysconf", return_value=100),
          patch.object(metrics, "process_time", return_value=1.5),
          patch.object(metrics, "_waited_seconds", return_value=7.0) as waited):
        yield Path(directory), waited


def process(proc, pid, parent, ticks, *, children="", threads=1, pss=10):
    path = proc / str(pid)
    task = path / "task" / str(pid)
    task.mkdir(parents=True, exist_ok=True)
    (task / "children").write_text(children)
    # A comm with embedded ')' and whitespace, then fields 3 through 17 of /proc/PID/stat.
    (path / "stat").write_text(f"{pid} (a ) worker) S {parent} " + "0 " * 9 + ticks)
    (path / "status").write_text(f"PPid: {parent}\nVmRSS: 100 kB\nThreads: {threads}\n")
    if pss is not None:
        (path / "smaps_rollup").write_text(f"Pss: {pss} kB\n")


class StageTreeTests(unittest.TestCase):
    def test_persistent_pool_then_nested_and_root_waits(self):
        with linux_tree() as (proc, waited):
            process(proc, 10, 0, "999 999 999 999", threads=2)
            task = proc / "10/task/11"
            task.mkdir()
            (task / "children").write_text("20 20 99 40")
            process(proc, 20, 10, "50 10 15 5", children="30", threads=3)
            process(proc, 30, 20, "20 0 0 0")
            process(proc, 40, 100, "900 0 0 0")  # PID now belongs to another parent.
            self.assertEqual(stages._linux_process_tree(10), (300 * 1024, 30 * 1024, 3, 6))
            usage = stages.Resources()
            self.assertEqual(usage.start_cpu, 9.5)
            process(proc, 20, 10, "150 10 15 5", children="30")
            usage.mark("fit_g1")
            process(proc, 20, 10, "350 10 35 5")  # PID 20 waited for 30.
            usage.mark("fit_g3")
            (task / "children").write_text("")
            waited.return_value += 4.25
            usage.mark("cpu_worker_accounting")
            summary = usage.summary()
        self.assertEqual([s["cpu_seconds"] for s in summary["stages"].values()], [1.0, 2.0, 0.25])
        self.assertEqual(summary["cpu_seconds"], 3.25)

    def test_sequential_tracked_runs_charge_only_incremental_cpu(self):
        with linux_tree() as (proc, waited), patch.object(metrics, "_process_snapshot", return_value=None):
            process(proc, 10, 0, "0 0 0 0", children="20")
            process(proc, 20, 10, "100 0 0 0")
            with metrics.ProcessUsage() as first:
                process(proc, 20, 10, "300 0 0 0")
            with metrics.ProcessUsage() as second:
                process(proc, 10, 0, "0 0 0 0")
                waited.return_value += 5.25
        self.assertEqual(first.summary()["cpu_s"], 2.0)
        self.assertEqual(second.summary()["cpu_s"], 2.25)

    def test_wait_during_scan_discards_raced_snapshot(self):
        with (linux_tree() as (_, waited),
              patch.object(metrics, "_live_cpu_seconds", side_effect=[3.0, 0.0])):
            waited.side_effect = [7.0, 10.0]
            self.assertEqual(metrics.tree_cpu_seconds(), 11.5)

    def test_temporary_counter_drop_does_not_inflate_stage_totals(self):
        with patch.object(stages, "tree_cpu_seconds", side_effect=[1.0, 3.0, 2.99, 4.0, 4.0]):
            usage = stages.Resources()
            usage.mark("fit")
            usage.mark("cleanup")
            usage.mark("verify")
            summary = usage.summary()
        self.assertEqual([s["cpu_seconds"] for s in summary["stages"].values()], [2.0, 0.0, 1.0])
        self.assertEqual(summary["cpu_seconds"], 3.0)

    def test_missing_procfs_and_non_linux_keep_waited_accounting(self):
        with linux_tree() as (proc, _):
            self.assertEqual(metrics.tree_cpu_seconds(), 8.5)
            self.assertIsNone(stages._linux_process_tree(10))
            process(proc, 10, 0, "0 0 0 0", children="20")
            process(proc, 20, 10, "200 0 0 0", pss=None)
            self.assertEqual(stages._linux_process_tree(10), (200 * 1024, None, 2, 2))
            with patch.object(metrics.sys, "platform", "darwin"):
                self.assertEqual(metrics.tree_cpu_seconds(), 8.5)

    def test_missing_task_children_retains_only_root_memory(self):
        with linux_tree() as (proc, _):
            process(proc, 10, 0, "0 0 0 0", threads=2, pss=17)
            (proc / "10/task/10/children").unlink()
            self.assertIsNone(metrics._process_snapshot(10))
            with patch.object(stages.time, "perf_counter", side_effect=[0, 1, 1, 2, 2]):
                usage = stages.Resources()
                with patch.object(usage.stop, "wait", side_effect=lambda _: usage.stop.set()):
                    usage._sample()
                usage.mark("fit")
                summary = usage.summary()
        for data in (summary, summary["stages"]["fit"]):
            self.assertEqual(data["process_tree_sample_count"], 0)
            self.assertIsNone(data["process_tree_peak_rss_bytes"])
            self.assertIsNone(data["process_tree_peak_pss_bytes"])
            self.assertIsNone(data["process_tree_peak_threads"])
            self.assertEqual(data["root_process_sample_count"], 1)
            self.assertEqual(data["root_process_peak_rss_bytes"], 100 * 1024)
            self.assertEqual(data["root_process_mean_pss_bytes"], 17 * 1024)
            self.assertEqual(data["root_process_peak_threads"], 2)

    def test_root_samples_end_previous_tree_interval(self):
        with linux_tree():
            usage = stages.Resources()
            usage.samples = [
                stages._Sample(0, 300, 100, 2, 4),
                stages._Sample(1, 500, 400, 1, 6, root_only=True),
                stages._Sample(3, 300, 300, 2, 4),
            ]
            data = usage._memory(0, 4)
        self.assertEqual(data["process_tree_pss_sampled_seconds"], 2)
        self.assertEqual(data["process_tree_mean_pss_bytes"], 200)
        self.assertEqual(data["process_tree_peak_rss_bytes"], 300)
        self.assertEqual(data["root_process_pss_sampled_seconds"], 2)
        self.assertEqual(data["root_process_mean_pss_bytes"], 400)

    def test_weighted_pss_uses_observed_intervals_and_independent_peaks(self):
        with (linux_tree(), patch.object(stages.time, "perf_counter", side_effect=[0, 0.5, 5.5, 5.5])):
            usage = stages.Resources()
            usage.mark("short")
            usage.samples = [
                stages._Sample(1, 200, 100, 2, 8),
                stages._Sample(2, 400, None, 3, 5),
                stages._Sample(2.5, 350, 300, 1, 1),
            ]
            usage.mark("fit")
            summary = usage.summary()
        self.assertIsNone(summary["stages"]["short"]["process_tree_mean_pss_bytes"])
        for data in (summary, summary["stages"]["fit"]):
            self.assertEqual(data["process_tree_sample_count"], 3)
            self.assertEqual(data["process_tree_peak_rss_bytes"], 400)
            self.assertEqual(data["process_tree_peak_pss_bytes"], 300)
            self.assertEqual(data["process_tree_mean_pss_bytes"], 250)
            self.assertEqual(data["process_tree_pss_sampled_seconds"], 4)
            self.assertEqual(data["process_tree_peak_processes"], 3)
            self.assertEqual(data["process_tree_peak_threads"], 8)


if __name__ == "__main__":
    unittest.main()
