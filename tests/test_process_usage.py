"""Small fixtures for run-scoped resource sampling."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from rtn import process_usage as metrics


class ProcessUsageTests(unittest.TestCase):
    def test_descendants_from_all_threads_and_disappearing_processes(self):
        with TemporaryDirectory() as work:
            proc = Path(work)

            def process(pid, ppid, rss, threads, children):
                path = proc / str(pid)
                for tid, descendants in children.items():
                    task = path / "task" / str(tid)
                    task.mkdir(parents=True)
                    (task / "children").write_text(descendants)
                (path / "status").write_text(f"PPid:\t{ppid}\nVmRSS:\t{rss} kB\nThreads:\t{threads}\n")

            process(10, 0, 2048, 2, {10: "", 11: "20 99 40"})
            process(20, 10, 4096, 3, {20: "30"})
            process(30, 20, 1024, 1, {30: ""})
            process(40, 100, 8192, 4, {40: ""})
            self.assertEqual(metrics._process_snapshot(10, proc), (7.0, 3, 6))
            self.assertIsNone(metrics._process_snapshot(99, proc))

    def test_wall_and_cpu_measurements_survive_analysis_failure(self):
        class AnalysisError(Exception):
            pass

        usage = metrics.ProcessUsage()
        with self.assertRaises(AnalysisError), usage:
            subprocess.run([sys.executable, "-c", "sum(i * i for i in range(50_000))"], check=True)
            raise AnalysisError
        summary = usage.summary()
        self.assertGreater(summary["elapsed_s"], 0)
        self.assertGreater(summary["cpu_s"], 0)
        self.assertAlmostEqual(summary["avg_cpus"], summary["cpu_s"] / summary["elapsed_s"])
        self.assertNotIn("gpu_model", summary)
        self.assertEqual(usage.summary(), summary)

    def test_gpu_probe_requires_a_unique_physical_device(self):
        test_cases = (
            ({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "3"}, "", "3"),
            ({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "0,1"}, "0", None),
            ({"PBS_JOBID": "1", "PBS_NGPUS": "1", "CUDA_VISIBLE_DEVICES": "0"}, "3", "3"),
            ({"PBS_JOBID": "1", "PBS_NGPUS": "1", "CUDA_VISIBLE_DEVICES": "0"}, "0\n1", None),
            ({"PBS_JOBID": "1", "CUDA_VISIBLE_DEVICES": "GPU-a12b-34cd"}, "", "GPU-a12b-34cd"),
            ({"PBS_JOBID": "1", "PBS_NGPUS": "1", "CUDA_VISIBLE_DEVICES": "-1"}, "0", None),
            ({"PBS_JOBID": "1"}, "0", None),
            ({}, "0", None),
        )
        for environment, discovered, expected in test_cases:
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                with patch.object(metrics, "_smi", return_value=discovered) as probe:
                    self.assertEqual(metrics._gpu_device(), expected)
                    if not expected or expected == environment.get("SLURM_JOB_GPUS"):
                        if "\n" not in discovered:
                            probe.assert_not_called()

    def test_gpu_sample_omits_unsupported_values_and_handles_missing_tool(self):
        with patch.object(metrics, "_smi", return_value="NVIDIA RTX 4090, [N/A], 400, 24564"):
            self.assertEqual(metrics._gpu_snapshot("0"), ("NVIDIA RTX 4090", None, 400, 24564))
        with patch.object(metrics.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(metrics._gpu_snapshot("0"))

    def test_summary_aggregates_observed_process_and_gpu_peaks(self):
        gpu_ready = Event()
        sampled = 0

        def gpu_snapshot(device):
            nonlocal sampled
            self.assertEqual(device, "3")
            sampled += 1
            if sampled == 1:
                return "NVIDIA RTX 4090", 0, 100, 24564
            if sampled == 2:
                gpu_ready.set()
                return "NVIDIA RTX 4090", 60, 400, 24564
            return "NVIDIA RTX 4090", None, None, 24564

        with (patch.dict(os.environ, {"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "3"}, clear=True),
              patch.object(metrics.sys, "platform", "linux"), patch.object(metrics, "_SAMPLE_MS", 10),
              patch.object(metrics, "_process_snapshot", return_value=(7.5, 3, 6)),
              patch.object(metrics, "_gpu_snapshot", side_effect=gpu_snapshot), metrics.ProcessUsage(gpu=True) as usage):
            self.assertTrue(gpu_ready.wait(timeout=2))
        self.assertEqual({key: value for key, value in usage.summary().items()
                          if key not in ("elapsed_s", "cpu_s", "avg_cpus")}, {
            "peak_ram_mib": 7.5, "ram_metric": "process_tree_rss_sum", "ram_sample_ms": 10,
            "processes": 3, "peak_threads": 6, "gpu_model": "NVIDIA RTX 4090", "gpu_sample_ms": 10,
            "gpu_avg_pct": 30, "gpu_peak_pct": 60, "gpus_used": 1, "vram_mib": 24564,
            "peak_vram_mib": 400,
        })

    def test_external_monitor_disables_gpu_probe(self):
        with (patch.dict(os.environ, {"RTN_EXTERNAL_GPU_MONITOR": "1"}),
              patch.object(metrics.sys, "platform", "linux"),
              patch.object(metrics, "_gpu_device") as probe, metrics.ProcessUsage(gpu=True) as usage):
            pass
        probe.assert_not_called()
        self.assertNotIn("gpu_model", usage.summary())
