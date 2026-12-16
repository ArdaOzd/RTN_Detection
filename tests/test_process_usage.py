"""Small fixtures for run-scoped resource sampling."""

from itertools import chain, repeat
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from rtn import process_usage as metrics
from rtn.processing import read, uuid7, write
from rtn.tracking import by_id, spool
from scripts import benchmark_blocks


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
        summary.clear()
        self.assertIn("cpu_s", usage.summary())

    def test_gpu_probe_requires_a_unique_physical_device(self):
        test_cases = (
            ({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "3"}, None, "3"),
            ({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "3", "CUDA_VISIBLE_DEVICES": "0"}, "0", "0"),
            ({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "3", "SLURM_GPUS_ON_NODE": "1"}, "0", "0"),
            ({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "3", "CUDA_VISIBLE_DEVICES": "0"}, "0\n3", "3"),
            ({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "3", "CUDA_VISIBLE_DEVICES": "0"}, "0\n1", None),
            ({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "0,1"}, None, None),
            ({"PBS_JOBID": "1", "PBS_NGPUS": "1", "CUDA_VISIBLE_DEVICES": "0"}, "3", "3"),
            ({"PBS_JOBID": "1", "PBS_NGPUS": "1", "CUDA_VISIBLE_DEVICES": "0"}, "0\n1", None),
            ({"PBS_JOBID": "1", "CUDA_VISIBLE_DEVICES": "GPU-a12b-34cd"}, None, "GPU-a12b-34cd"),
            ({"PBS_JOBID": "1", "PBS_NGPUS": "1", "CUDA_VISIBLE_DEVICES": "-1"}, None, None),
            ({"PBS_JOBID": "1"}, None, None),
            ({}, None, None),
        )
        for environment, discovered, expected in test_cases:
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                with patch.object(metrics, "_smi", return_value=discovered or "") as probe:
                    self.assertEqual(metrics._gpu_device(), expected)
                    if discovered is None:
                        probe.assert_not_called()
                    else:
                        probe.assert_called_once_with("--query-gpu=index")

    def test_benchmark_rejects_an_ambiguous_gpu(self):
        with patch.dict(os.environ, {"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "0,1"}, clear=True):
            with self.assertRaises(RuntimeError):
                metrics.gpu_monitor_device()

    def test_direct_pbs_benchmark_uses_qstat_grant_for_trace(self):
        with TemporaryDirectory() as work:
            config = benchmark_blocks.Config(None, {"SCHEDULER": "pbs", "REFERENCE": work, "RESULTS_ROOT": work})
            with (patch.dict(os.environ, {"PBS_JOBID": "1", "PBS_NCPUS": "1", "RTN_SUBMITTED_COMMIT": "a" * 40},
                             clear=True),
                  patch.object(sys, "argv", ["benchmark", "run", "trf", "--cameras", "c4"]),
                  patch.object(benchmark_blocks.Config, "load", return_value=config),
                  patch.object(benchmark_blocks, "check_input", return_value=Path(work)),
                  patch.object(benchmark_blocks.subprocess, "run") as query,
                  patch.object(metrics, "_smi", return_value="3") as probe,
                  patch.object(benchmark_blocks.subprocess, "Popen", side_effect=FileNotFoundError) as launch):
                query.return_value.stdout = json.dumps({"Jobs": {"1": {"exec_vnode": "(node:ngpus=0)"}}})
                with self.assertRaisesRegex(RuntimeError, "one GPU"):
                    benchmark_blocks.main()
                probe.assert_not_called()
                launch.assert_not_called()
                query.return_value.stdout = json.dumps({"Jobs": {"1": {"exec_vnode": "(node:ngpus=1)"}}})
                # Stop at the launch boundary without running a benchmark or accessing a device.
                with self.assertRaises(FileNotFoundError):
                    benchmark_blocks.main()
                self.assertEqual(query.call_count, 2)
                probe.assert_called_once_with("--query-gpu=index")
                self.assertEqual(launch.call_args.args[0][:4], ["nvidia-smi", "--id", "3", "--loop-ms=250"])
                self.assertNotIn("PBS_NGPUS", os.environ)

    def test_verified_pbs_fallback_requires_the_same_scheduler_and_one_device(self):
        for env, scheduler, found in (
            ({"PBS_JOBID": "1"}, None, "0"),
            ({"PBS_JOBID": "1"}, "slurm", "0"),
            ({}, "pbs", "0"),
            ({"PBS_JOBID": "1", "SLURM_JOB_ID": "1"}, "pbs", "0"),
            ({"PBS_JOBID": "1", "PBS_NGPUS": "0"}, "pbs", "0"),
            ({"PBS_JOBID": "1", "CUDA_VISIBLE_DEVICES": ""}, "pbs", "0"),
            ({"PBS_JOBID": "1"}, "pbs", "0\n1"),
            ({"PBS_JOBID": "1"}, "pbs", ""),
        ):
            with (self.subTest(env=env, scheduler=scheduler, found=found),
                  patch.dict(os.environ, env, clear=True), patch.object(metrics, "_smi", return_value=found),
                  self.assertRaises(RuntimeError)):
                metrics.gpu_monitor_device(verified_scheduler=scheduler)

    def test_trace_requires_a_live_monitor_and_preserves_receipt_fields(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "trace.csv"
            path.write_text("GPU, 560, 0, 0, 100, 8000, 40\nGPU, 560, 80, 14, 400, 8000, 100\n")
            monitor = Mock()
            monitor.poll.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "exited"):
                metrics.finish_gpu_trace(monitor, path)
            monitor.terminate.assert_not_called()
            monitor.poll.return_value = None
            summary = metrics.finish_gpu_trace(monitor, path)
            monitor.terminate.assert_called_once()
            monitor.wait.assert_called_once_with(timeout=10)
            self.assertEqual(metrics.gpu_receipt(path, summary), {
                "gpu_model": "GPU", "gpu_avg_pct": 40, "gpu_peak_pct": 80, "gpu_sample_ms": 250,
                "peak_vram_mib": 400, "vram_mib": 8000, "gpus_used": 1,
            })

    def test_trace_timeout_reaps_monitor_and_preserves_launch_error(self):
        with (TemporaryDirectory() as work, patch.object(benchmark_blocks, "monitor_gpu") as start,
              patch.object(benchmark_blocks.subprocess, "Popen", side_effect=FileNotFoundError)):
            monitor = start.return_value
            monitor.poll.return_value = None
            monitor.wait.side_effect = [subprocess.TimeoutExpired("monitor", 10), 0]
            with self.assertRaises(FileNotFoundError):
                benchmark_blocks.measure(Path(work), Path(work) / "output", "trf", 1)
            monitor.kill.assert_called_once()
            self.assertEqual(monitor.wait.call_count, 2)

    def test_partial_gpu_trace_preserves_outer_timing_and_analyzer_failure(self):
        for exit_code, reason in ((0, "gpu-trace-failed"), (1, "fit-failed")):
            with self.subTest(exit_code=exit_code), TemporaryDirectory() as work:
                root = Path(work)
                config = benchmark_blocks.Config(None, {"RESULTS_ROOT": work})
                record = dict(kind="run", experiment_id=uuid7(), job_id=uuid7(), run_id=uuid7(),
                              stage="fit-refine", site="fel", status="failed" if exit_code else "completed",
                              end_reason="fit-failed" if exit_code else "normal-exit", note="Synthetic fit.")
                usage = Mock(ru_utime=1.5, ru_stime=0.5, ru_maxrss=10)

                def finish(*args):
                    write(root / "trf/processing.jsonl", [record])
                    (root / "trf.gpu.csv").write_text("partial")
                    return 1, exit_code << 8, usage

                with (patch.object(benchmark_blocks, "monitor_gpu") as start,
                      patch.object(benchmark_blocks.Config, "load", return_value=config),
                      patch.object(benchmark_blocks.subprocess, "Popen"),
                      patch.object(benchmark_blocks.os, "wait4", side_effect=finish),
                      patch.object(benchmark_blocks.time, "perf_counter", side_effect=[2, 5])):
                    start.return_value.poll.return_value = 1
                    message = "Analyzer failed" if exit_code else "Incomplete GPU trace"
                    with self.assertRaisesRegex(RuntimeError, message):
                        benchmark_blocks.measure(root, root, "trf", 2)
                saved, = read(root / "trf/processing.jsonl")
                self.assertEqual(read(spool(config) / (record["run_id"] + ".run")), [saved])
                self.assertEqual((saved["status"], saved["end_reason"]), ("failed", reason))
                self.assertEqual((saved["elapsed_s"], saved["cpu_s"], saved["exit_code"]), (3, 2, exit_code))
                index = by_id(config, record["run_id"])
                timing = json.loads((index / "timing").read_text())
                self.assertEqual(timing["gpu_trace_status"], "incomplete")
                self.assertNotIn("gpu", timing)
                self.assertTrue((index / "gpu").samefile(root / "trf.gpu.csv"))

    def test_gpu_sample_omits_unsupported_values_and_handles_missing_tool(self):
        with patch.object(metrics, "_smi", return_value="NVIDIA RTX 4090, [N/A], 400, 24564"):
            self.assertEqual(metrics._gpu_snapshot("0"), ("NVIDIA RTX 4090", None, 400, 24564))
        with patch.object(metrics.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(metrics._gpu_snapshot("0"))

    def test_summary_aggregates_observed_process_and_gpu_peaks(self):
        gpu_ready = Event()
        sampled = 0

        def gpu_snapshot(_):
            nonlocal sampled
            sampled += 1
            if sampled == 1:
                return "NVIDIA RTX 4090", 0, 100, 24564
            if sampled == 2:
                gpu_ready.set()
                return "NVIDIA RTX 4090", 60, 400, 24564
            return "NVIDIA RTX 4090", None, None, 24564

        processes = chain([(7.5, 1, 2), (6.0, 3, 5), (5.0, 2, 6)], repeat((4.0, 1, 2)))
        with (patch.dict(os.environ, {"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "3"}, clear=True),
              patch.object(metrics.sys, "platform", "linux"), patch.object(metrics, "_SAMPLE_MS", 10),
              patch.object(metrics, "_process_snapshot", side_effect=processes),
              patch.object(metrics, "_gpu_snapshot", side_effect=gpu_snapshot) as gpu_probe,
              metrics.ProcessUsage(gpu=True) as usage):
            self.assertTrue(gpu_ready.wait(timeout=2))
        self.assertTrue(all(call.args == ("3",) for call in gpu_probe.call_args_list))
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
