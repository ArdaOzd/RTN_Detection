"""Read site settings and launch modular jobs without running configuration as code."""

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from rtn.runtime import NATIVE_LIMITS, _positive, _quota_limits, _scheduler_limits


ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / ".config"
DEFAULT_CPU_LIMIT = 6
_budget = ContextVar("analysis_cpu_budget", default=None)
PATH_KEYS = {"DATA_ROOT", "RESULTS_ROOT", "REFERENCE", "GPU_PYTHONHOME", "GPU_SITE_PACKAGES",
             "PBS_BIN", "SLURM_BIN"}


class JobParser(argparse.ArgumentParser):
    """Keep path arguments out of scheduler logs on a malformed command."""

    def error(self, message):
        super().error("Invalid job arguments. See --help.")


class Config:
    def __init__(self, path, values):
        self.file = path
        self.values = values
        self.scheduler = self.get("SCHEDULER") or "local"
        if self.scheduler not in {"local", "pbs", "slurm"}:
            raise ValueError("SCHEDULER must be local, pbs or slurm")

    @classmethod
    def load(cls, path=None):
        selected = path or os.environ.get("RTN_CONFIG")
        path = Path(selected).absolute() if selected else CONFIG_FILE
        try:
            lines = path.read_text().splitlines()
        except FileNotFoundError:
            if selected:
                raise ValueError("The selected configuration file is unavailable") from None
            lines = []
        values = {}
        for line_number, line in enumerate(lines, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            key = key.strip()
            try:
                parts = shlex.split(value, comments=True, posix=True)
            except ValueError:
                parts = [None, None]
            if (not separator or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key)
                    or key in values or len(parts) > 1):
                raise ValueError(f"Invalid or duplicate setting on configuration line {line_number}")
            values[key] = parts[0] if parts else ""
        return cls(path, values)

    def get(self, key, default=""):
        return self.values.get(key) or default

    def path(self, key, default=None):
        if key == "RESULTS_ROOT" and default is None:
            default = "runs"
        value = self.get(key, default)
        return ROOT / value if value is not None else None

    def location(self, key, value):
        """Interpret a run path under the configured root or the caller's directory."""
        return ((self.path(key) or Path.cwd()) / value).absolute()

    def result_path(self, value):
        """Check the destination, preserving the root alias used by the processing index."""
        root = self.path("RESULTS_ROOT")
        base = root.resolve()
        destination = self.location("RESULTS_ROOT", value).resolve()
        if destination == base or not destination.is_relative_to(base):
            raise ValueError("Choose a destination under RESULTS_ROOT")
        return root / destination.relative_to(base)

    def interpreter(self, cuda=False):
        value = self.get("GPU_PYTHON") if cuda else ""
        value = value or self.get("PYTHON", sys.executable)
        return str(ROOT / value) if "/" in value else value

    def command(self, name):
        key = "SLURM_BIN" if name == "sbatch" else "PBS_BIN"
        directory = self.path(key)
        return str(directory / name) if directory else name

    def runtime(self, cuda=False):
        env = os.environ.copy()
        env.update(dict.fromkeys(NATIVE_LIMITS, "1"))
        if self.file.is_file():
            env["RTN_CONFIG"] = str(self.file)
        env.pop("PYTHONHOME", None)
        paths = [str(ROOT)]
        if cuda:
            home = self.path("GPU_PYTHONHOME")
            packages = self.path("GPU_SITE_PACKAGES")
            if home:
                env["PYTHONHOME"] = str(home)
                libraries = [str(home / "lib64"), str(home / "lib")]
                if env.get("LD_LIBRARY_PATH"):
                    libraries.append(env["LD_LIBRARY_PATH"])
                env["LD_LIBRARY_PATH"] = os.pathsep.join(libraries)
            if packages:
                paths.append(str(packages))
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        return self.interpreter(cuda), env

    def request(self, *, cuda=False, walltime=None, cpus=None):
        """Resolve the same effective limits for the scheduler and the run receipt."""
        prefix = "GPU" if cuda else "CPU"
        if cpus is None:
            # Older study profiles may still request eight or more CPUs.
            requested = _positive(self.get(f"{prefix}_CPUS", "4" if cuda else str(DEFAULT_CPU_LIMIT)))
            cpus = min(requested, DEFAULT_CPU_LIMIT) if requested else None
        elif type(cpus) is not int or cpus < 1:
            raise ValueError("The explicit CPU request must be a positive integer")
        memory = self.get(f"{prefix}_MEMORY", "16G" if cuda else "8G")
        walltime = walltime or self.get(f"{prefix}_WALLTIME", "00:40:00")
        if not cpus or not re.fullmatch(r"\d+(?:[KMGT](?:B)?)?", memory, re.IGNORECASE):
            raise ValueError(f"Invalid {prefix}_CPUS or {prefix}_MEMORY")
        return cpus, memory, walltime

    def submission(self, script, arguments, *, cuda=False, walltime=None, cpus=None):
        """Build a request for one node, with one GPU when selected by the fitter."""
        if active_scheduler():
            raise RuntimeError("Run directly inside an existing allocation")
        if self.scheduler == "local":
            raise RuntimeError("Set SCHEDULER to pbs or slurm in the configuration to submit")
        cpus, memory, walltime = self.request(cuda=cuda, walltime=walltime, cpus=cpus)
        queue = self.get("GPU_QUEUE" if cuda else "CPU_QUEUE")
        gpu_type = self.get("GPU_TYPE") if cuda else ""
        if gpu_type and not re.fullmatch(r"[a-zA-Z0-9_.-]+", gpu_type):
            raise ValueError("Invalid GPU_TYPE")
        if cuda and self.get("GPU_COUNT", "1") != "1":
            raise ValueError("The modular fitter supports GPU_COUNT=1")
        if self.scheduler == "slurm":
            # Use explicit units on both schedulers. Unitless memory means MiB.
            slurm_memory = memory.upper().removesuffix("B")
            request = [self.command("sbatch"), "--parsable", "--nodes=1", "--ntasks=1",
                       f"--cpus-per-task={cpus}", f"--mem={slurm_memory}", f"--time={walltime}"]
            if queue:
                request.append(f"--partition={queue}")
            if cuda:
                gres = f"gpu:{gpu_type}:1" if gpu_type else "gpu:1"
                request.append(f"--gres={gres}")
            return [*request, str(script), *arguments]
        pbs_memory = memory.lower()
        if pbs_memory[-1].isdigit():
            pbs_memory += "mb"
        elif not pbs_memory.endswith("b"):
            pbs_memory += "b"
        select = f"select=1:ncpus={cpus}:mem={pbs_memory}"
        if cuda:
            select += ":ngpus=1"
            if gpu_type:
                select += f":gpu_type={gpu_type}"
        request = [self.command("qsub"), "-N", "rtn-analyzer", "-l", select, "-l", f"walltime={walltime}"]
        if queue:
            request.extend(("-q", queue))
        return [*request, "--", "/bin/bash", str(script), *arguments]

    def require_allocation(self, *, cuda=False, scheduled=False):
        scheduler = active_scheduler()
        if self.scheduler != "local" and self.scheduler != scheduler:
            raise RuntimeError("Use an allocation from the configured scheduler or submit with --submit")
        if not scheduler:
            if cuda or scheduled:
                raise RuntimeError("This run requires a scheduler allocation")
            return None
        if cuda:
            self._require_gpu(scheduler)
        return scheduler

    def _require_gpu(self, scheduler):
        if scheduler == "slurm":
            count = _positive(os.environ.get("SLURM_GPUS_ON_NODE"))
            ids = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
            if ids:
                count = len(ids.split(","))
        else:
            count = _positive(os.environ.get("PBS_NGPUS"))
            if not count:
                count = self._pbs_gpus()
        if count != 1:
            raise RuntimeError("The fitter requires one GPU granted by the scheduler")

    def _pbs_gpus(self):
        try:
            result = subprocess.run(
                [self.command("qstat"), "-f", "-F", "json", os.environ["PBS_JOBID"]],
                check=True, capture_output=True, text=True, timeout=10,
            )
            job, = json.loads(result.stdout)["Jobs"].values()
            # exec_vnode records the allocation and includes ngpus when granted.
            grants = re.findall(r":ngpus=(\d+)(?=[:)])", job.get("exec_vnode", ""))
            return sum(map(int, grants)) if grants else _positive(job["Resource_List"].get("ngpus"))
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
            return None


def active_scheduler():
    slurm = bool(os.environ.get("SLURM_JOB_ID"))
    pbs = bool(os.environ.get("PBS_JOBID"))
    if slurm and pbs:
        raise RuntimeError("The active scheduler is ambiguous")
    return "slurm" if slurm else "pbs" if pbs else None


def cpu_capacity(*limits):
    """Keep process workers within affinity and all effective cgroup CPU quotas."""
    local = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    available = min((local, *limits, *_quota_limits()))
    if available < 1:
        raise ValueError("No CPU available")
    return available


@contextmanager
def limit_allocation(count):
    """Reserve part of this grant for a concurrent stage in a separate process."""
    if type(count) is not int or count < 1 or count > allocation():
        raise ValueError("Invalid CPU share of the current allocation")
    token = _budget.set(count)
    try:
        yield
    finally:
        _budget.reset(token)


def allocation():
    """Return a conservative local CPU budget from the scheduler and OS grants."""
    scheduler = active_scheduler()
    if scheduler is None:
        raise RuntimeError("This run requires a scheduler allocation")
    if scheduler == "slurm" and os.environ.get("SLURM_NTASKS", "1") != "1":
        raise RuntimeError("Run inside a single-task Slurm job")
    grants = tuple(_scheduler_limits())
    available = cpu_capacity(*(grants or (1,)))
    return min(available, _budget.get() or available)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    modes = parser.add_subparsers(dest="action", required=True)
    get_parser = modes.add_parser("get", help="Read one setting, resolving configured paths")
    get_parser.add_argument("key")
    command_parser = modes.add_parser("command", help="Resolve a scheduler command")
    command_parser.add_argument("name", choices=("qstat", "qsub", "sbatch"))
    modes.add_parser("allocation", help="Read the effective CPU budget within an allocation")
    execute = modes.add_parser("exec", help="Run a Python module using the configured runtime")
    execute.add_argument("--allocated", action="store_true", help="Require a scheduler allocation")
    execute.add_argument("device", choices=("cpu", "cuda"))
    execute.add_argument("module")
    execute.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    config = Config.load(args.config)
    if args.action == "get":
        key = args.key
        if key in PATH_KEYS:
            print(config.path(key) or "")
        elif key in {"PYTHON", "GPU_PYTHON"}:
            print(config.interpreter(key == "GPU_PYTHON"))
        else:
            print(config.get(key))
    elif args.action == "command":
        print(config.command(args.name))
    elif args.action == "allocation":
        config.require_allocation(scheduled=True)
        print(allocation())
    else:
        cuda = args.device == "cuda"
        if args.allocated or cuda:
            config.require_allocation(cuda=cuda, scheduled=args.allocated)
            allocation()
        executable, env = config.runtime(cuda)
        command = [args.module, *args.arguments]
        # The analyzer and both benchmark arms create their own process receipts.
        if (args.allocated and args.module.startswith(("codes.modular.", "codes.singular."))
                and args.module not in ("codes.modular.main", "codes.modular.pipeline",
                                        "codes.modular.jobs.benchmark_analyzer",
                                        "codes.modular.cluster")):
            command = ["rtn.stage_runner", args.device, *command]
        if cuda and active_scheduler() == "pbs":
            # require_allocation has verified the grant, including qstat fallback.
            env["PBS_NGPUS"] = "1"
        os.execvpe(executable, [executable, "-u", "-m", *command], env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        if isinstance(error, OSError):
            sys.exit("Unable to read the configuration or launch the Python runtime")
        sys.exit(str(error))
