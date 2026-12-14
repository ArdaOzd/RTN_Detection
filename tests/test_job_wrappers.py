"""Exercise the Bash launchers against simulated single-node grants."""

import json
import os
from pathlib import Path
import shlex
import sys
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from codes.modular.cluster import ROOT
from rtn.processing import read


JOBS = ROOT / "codes" / "modular" / "jobs"


@unittest.skipUnless(which("bash") and which("python3"), "Job wrappers require Bash and Python")
class JobWrapperTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="rtn jobs ")
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.config = self.work / ".config"
        self.receipt = self.work / "calls.jsonl"
        self.reference = self.work / "paper inputs"
        self.results = self.work / "run outputs"
        runtime = """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys
with open(os.environ['WRAPPER_RECEIPT'], 'a') as log:
    log.write(json.dumps([Path(sys.argv[0]).name, os.environ['OMP_NUM_THREADS'], sys.argv[1:]]) + '\\n')
"""
        self.cpu = self.make_executable("cpu runtime", runtime)
        self.gpu = self.make_executable("gpu runtime", runtime)
        self.make_executable("gtime", """#!/usr/bin/env python3
import subprocess
import sys
raise SystemExit(subprocess.run(sys.argv[6:]).returncode)
""")
        self.env = {"PATH": f"{self.work}{os.pathsep}{os.defpath}", "RTN_CONFIG": self.config.name,
                    "WRAPPER_RECEIPT": str(self.receipt), "OMP_NUM_THREADS": "12"}
        self.env["PATH"] += os.pathsep + str(Path(which("python3")).parent)

    def make_executable(self, name, contents):
        script = self.work / name
        script.write_text(contents)
        script.chmod(0o700)
        return script

    def configure(self, scheduler):
        values = {"SCHEDULER": scheduler, "PYTHON": self.cpu, "GPU_PYTHON": self.gpu,
                  "REFERENCE": self.reference, "RESULTS_ROOT": self.results}
        self.config.write_text("".join(f"{key}={shlex.quote(str(value))}\n" for key, value in values.items()))

    def launch(self, job, arguments, grant=None):
        return subprocess.run([which("bash"), JOBS / job, *arguments], cwd=self.work,
                              env={**self.env, **(grant or {})}, capture_output=True, text=True, timeout=15)

    def calls(self):
        return [json.loads(row) for row in self.receipt.read_text().splitlines()]

    def test_pbs_cpu_benchmark_keeps_camera_arm_and_configured_paths(self):
        self.configure("pbs")
        grant = {"PBS_JOBID": "1.batch", "PBS_NCPUS": "2"}
        run = self.launch("benchmark_analyzer.sh", ["cpu", "old", "new"], grant)
        self.assertEqual(run.returncode, 0, run.stderr)
        expected = []
        for name, arm in (("old", "direct"), ("new", "composed")):
            for camera in ("c4", "c5"):
                args = ["-u", "-m", "codes.modular.jobs.benchmark_analyzer", str(self.reference / "inputs" / camera),
                        str(self.results / "measurements" / name / "cpu" / camera), camera, "cpu", arm]
                expected.append([self.cpu.name, "1", args])
        self.assertEqual(self.calls(), expected)

    def test_slurm_trf_uses_configured_gpu_runtime_and_prepared_inputs(self):
        self.configure("slurm")
        grant = {"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "2", "SLURM_JOB_GPUS": "0"}
        run = self.launch("benchmark_analyzer.sh", ["trf", "old2"], grant)
        self.assertEqual(run.returncode, 0, run.stderr)
        for (interpreter, native_threads, args), camera in zip(self.calls(), ("c4", "c5"), strict=True):
            self.assertEqual((interpreter, native_threads), (self.gpu.name, "1"))
            self.assertEqual(args[3], str(self.reference / "prepared" / camera))
            self.assertEqual(args[-3:], [camera, "trf", "direct"])

    def test_jobs_reject_missing_or_wrong_grants_before_starting_payload(self):
        self.configure("pbs")
        self.assertNotEqual(self.launch("solver_summary.sh", []).returncode, 0)
        self.assertNotEqual(self.launch("solver_smoke.sh", ["trf"], {"SLURM_JOB_ID": "1"}).returncode, 0)
        self.assertFalse(self.receipt.exists())

    def test_scheduled_preparation_records_the_workload_and_resolves_artifacts(self):
        self.cpu = Path(sys.executable)
        self.configure("pbs")
        raw = self.work / "raw.npy"
        np.save(raw, np.random.default_rng(42).normal(200, 4, (200, 2, 3)).round())
        output = self.results / "prepared"
        env = dict(os.environ, PBS_JOBID="27.batch", PBS_NCPUS="1", RTN_CONFIG=str(self.config))
        result = subprocess.run(
            [sys.executable, "-m", "codes.modular.cluster", "exec", "--allocated", "cpu",
             "codes.modular.compare", "prepare", "--raw", str(raw), "--out", str(output),
             "--sensor", "c4", "--allow-nonpaper"], cwd=ROOT, env=env, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0)
        folder = self.results / ".processing"
        receipt, = folder.glob("*.run")
        row, = read(receipt)
        self.assertEqual((row["stage"], row["status"], row["pixels"], row["frames"]),
                         ("prepare", "completed", 6, 200))
        self.assertEqual((folder / "by-id" / row["run_id"] / "results").resolve(), output.resolve())
