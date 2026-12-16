"""Verify configured executable paths and scheduler grants without a cluster."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from codes.modular import cluster


class ClusterTests(unittest.TestCase):
    def test_sibling_stage_budget_never_expands_a_grant_and_restores_on_error(self):
        with (patch.dict(os.environ, {"PBS_JOBID": "1"}, clear=True),
              patch.object(cluster, "_scheduler_limits", return_value=(4,)),
              patch.object(cluster, "cpu_capacity", side_effect=lambda *limits: min(limits))):
            with self.assertRaises(RuntimeError), cluster.limit_allocation(3):
                self.assertEqual(cluster.allocation(), 3)
                for bad in (4, 0, True):
                    with self.assertRaises(ValueError), cluster.limit_allocation(bad):
                        pass
                with cluster.limit_allocation(1):
                    self.assertEqual(cluster.allocation(), 1)
                self.assertEqual(cluster.allocation(), 3)
                raise RuntimeError
            self.assertEqual(cluster.allocation(), 4)

    def setUp(self):
        project = TemporaryDirectory()
        self.addCleanup(project.cleanup)
        self.directory = Path(project.name)
        self.config_path = self.directory / "site config"

    def load(self, settings):
        self.config_path.write_text(settings)
        return cluster.Config.load(self.config_path)

    def test_result_path_keeps_root_alias_and_rejects_misplaced_outputs(self):
        root = self.directory / "volume"
        root.mkdir()
        alias = self.directory / "results"
        alias.symlink_to(root)
        config = self.load(f"RESULTS_ROOT='{alias}'")
        (root / "outside").symlink_to(self.directory)
        for value in ("run", root / "run", alias / "run"):
            self.assertEqual(config.result_path(value), alias / "run")
        for value in (".", "../run", self.directory / "run", "outside/run"):
            with self.assertRaisesRegex(ValueError, "RESULTS_ROOT"):
                config.result_path(value)

    def test_quoted_and_literal_configuration(self):
        config = self.load(
            'SCHEDULER=local\nDATA_ROOT="camera data" # relative to the project\n'
            "RESULTS_ROOT='$(touch unexpected)'\nPYTHON=python3\nGPU_PYTHON=.venv/bin/python\n")
        self.assertEqual(config.location("DATA_ROOT", Path("raw.npy")), cluster.ROOT / "camera data/raw.npy")
        self.assertEqual(config.path("RESULTS_ROOT"), cluster.ROOT / "$(touch unexpected)")
        self.assertEqual(config.location("DATA_ROOT", Path("/data/raw.npy")), Path("/data/raw.npy"))
        self.assertEqual(config.interpreter(), "python3")
        self.assertEqual(config.interpreter(cuda=True), str(cluster.ROOT / ".venv/bin/python"))
        self.assertEqual(config.location("RESULTS_ROOT", Path("result")),
                         cluster.ROOT / "$(touch unexpected)/result")
        self.assertEqual(self.load("").location("RESULTS_ROOT", Path("result")), cluster.ROOT / "runs/result")
        with self.assertRaisesRegex(ValueError, "line 2"):
            self.load("CPU_CPUS=1\nCPU_CPUS=2")
        with self.assertRaisesRegex(ValueError, "line 1"):
            self.load("export SCHEDULER=pbs")

    def test_runtime_keeps_virtualenv_path_and_sets_limits(self):
        config = self.load(
            "PYTHON=.venv/bin/python\nGPU_PYTHONHOME=runtime/py\n"
            "GPU_SITE_PACKAGES=.venv/lib/site-packages\n")
        executable, env = config.runtime(cuda=True)
        self.assertEqual(executable, str(cluster.ROOT / ".venv/bin/python"))
        self.assertEqual(env["RTN_CONFIG"], str(config.file))
        self.assertEqual(env["PYTHONHOME"], str(cluster.ROOT / "runtime/py"))
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[:2],
                         list(map(str, (cluster.ROOT, cluster.ROOT / ".venv/lib/site-packages"))))
        self.assertTrue(all(env[key] == "1" for key in cluster.NATIVE_LIMITS))
        self.assertNotIn("PYTHONHOME", config.runtime()[1])

    def test_cli_exec_uses_configured_runtime_and_passes_config(self):
        config = self.load(f"PYTHON={sys.executable}\nDATA_ROOT='camera data'\n")
        result = subprocess.run(
            [sys.executable, "-m", "codes.modular.cluster", "--config", str(config.file), "exec",
             "cpu", "codes.modular.cluster", "get", "DATA_ROOT"],
            cwd=cluster.ROOT, check=True, capture_output=True, text=True,
        )
        self.assertEqual(result.stdout.strip(), str(cluster.ROOT / "camera data"))

    def test_login_guard_and_pbs_gpu_query(self):
        config = self.load("SCHEDULER=pbs\nPBS_BIN=pbs/bin")
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "allocation"):
                config.require_allocation()
        with (patch.dict(os.environ, {"PBS_JOBID": "7.batch"}, clear=True),
              patch.object(cluster.subprocess, "run") as query):
            query.return_value.stdout = json.dumps({
                "Jobs": {"7.batch": {"exec_vnode": "(node:ncpus=3:ngpus=1)"}}})
            self.assertEqual(config.require_allocation(cuda=True), "pbs")
            self.assertEqual(query.call_args.args[0],
                             [str(cluster.ROOT / "pbs/bin/qstat"), "-f", "-F", "json", "7.batch"])
            query.return_value.stdout = json.dumps({
                "Jobs": {"7.batch": {"exec_vnode": "(node:ncpus=3)", "Resource_List": {"ngpus": 0}}}})
            with self.assertRaisesRegex(RuntimeError, "one GPU"):
                config.require_allocation(cuda=True)

    def test_cpu_limit_applies_to_profiles_and_allows_explicit_one_job_override(self):
        with patch.dict(os.environ, {}, clear=True):
            for scheduler in ("pbs", "slurm"):
                for cuda in (False, True):
                    key = "GPU_CPUS" if cuda else "CPU_CPUS"
                    for profile, override, expected in ((2, None, 2), (8, None, 6), (8, 9, 9)):
                        config = self.load(f"SCHEDULER={scheduler}\n{key}={profile}\n")
                        command = config.submission("job.sh", [], cuda=cuda, cpus=override)
                        if scheduler == "slurm":
                            self.assertIn(f"--cpus-per-task={expected}", command)
                        else:
                            self.assertIn(f"select=1:ncpus={expected}:", " ".join(command))
                    with self.assertRaises(ValueError):
                        config.submission("job.sh", [], cuda=cuda, cpus=0)

    def test_pbs_budget_distinguishes_ncpus_from_mpi_ranks(self):
        nodefile = self.directory / "nodes"
        nodefile.write_text("node\n")
        with (patch.dict(os.environ, {"PBS_JOBID": "8", "NCPUS": "12", "PBS_NODEFILE": str(nodefile)}, clear=True),
              patch.object(os, "sched_getaffinity", return_value=range(8), create=True),
              patch.object(cluster, "_quota_limits", return_value=[6])):
            self.assertEqual(cluster.allocation(), 6)
            del os.environ["NCPUS"]
            self.assertEqual(cluster.allocation(), 1)


if __name__ == "__main__":
    unittest.main()
