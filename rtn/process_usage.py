"""Best-effort resource measurements for one analysis and its children."""

import csv
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter, process_time

try:
    import resource
except ImportError:
    resource = None


_SAMPLE_MS = 1000
GPU_SAMPLE_MS = 250
GPU_FIELDS = "name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw"
_GPU_UUID = r"GPU-[0-9a-fA-F-]+"
_PROC = Path("/proc")


def _process_tree(pid, proc, read):
    """Read each process before its descendants, including other threads' children."""
    pending = [(pid, None)]
    seen = set()
    while pending:
        current, parent = pending.pop()
        if current in seen:
            continue
        process = proc / str(current)
        try:
            ppid, value = read(process)
        except (OSError, KeyError, ValueError, IndexError):
            continue
        if parent is not None and ppid != parent:
            continue  # The child exited and its PID was reused.
        seen.add(current)
        yield process, value
        try:
            for task in (process / "task").iterdir():
                try:
                    children = (task / "children").read_bytes().split()
                except OSError:
                    continue
                pending.extend((int(child), current) for child in children if child.isdigit())
        except OSError:
            continue


def _memory_status(process):
    fields = {b"PPid", b"VmRSS", b"Threads"}
    status = (process / "status").read_bytes().splitlines()
    values = dict(line.split(b":", 1) for line in status if line.partition(b":")[0] in fields)
    return int(values[b"PPid"]), (int(values[b"VmRSS"].split()[0]) * 1024, int(values[b"Threads"]))


def linux_tree_available(pid, proc=None):
    """Some Linux kernels expose status and smaps but omit task children."""
    proc = _PROC if proc is None else proc
    try:
        (proc / str(pid) / "task" / str(pid) / "children").read_bytes()
    except OSError:
        return False
    return True


def linux_memory(pid, proc=None, *, root_only=False):
    """Yield process directories with (RSS bytes, thread count), starting at the root."""
    proc = _PROC if proc is None else proc
    for member in _process_tree(pid, proc, _memory_status):
        yield member
        if root_only:
            break


def _process_snapshot(pid, proc=None):
    """Sum observed RSS and threads using only the Linux descendant tree."""
    if not linux_tree_available(pid, proc):
        return None
    rss = threads = processes = 0
    for _, (resident, thread_count) in linux_memory(pid, proc):
        rss += resident
        threads += thread_count
        processes += 1
    if processes:
        return rss / 2**20, processes, threads
    return None


def _cpu_ticks(process):
    # comm (field 2) can contain spaces and closing parentheses. Include the
    # process's own waited descendants, e.g. behind a persistent forkserver.
    fields = (process / "stat").read_bytes().rsplit(b")", 1)[1].split()
    return int(fields[1]), sum(int(fields[i]) for i in range(11, 15))  # utime through cstime


def _live_cpu_seconds():
    pid = os.getpid()
    root = _PROC / str(pid)
    ticks = sum(ticks for path, ticks in _process_tree(pid, _PROC, _cpu_ticks) if path != root)
    return ticks / os.sysconf("SC_CLK_TCK") if ticks else 0.0


def _waited_seconds():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return children.ru_utime + children.ru_stime


def tree_cpu_seconds():
    """Cumulative process and waited CPU, plus live descendants on Linux with procfs."""
    own = process_time()
    if resource is None:
        return own
    waited = _waited_seconds()
    if not sys.platform.startswith("linux"):
        return own + waited
    # Read each parent's waited counters before its remaining children. If a
    # root wait raced with the scan, discard that scan and retry once.
    live = _live_cpu_seconds()
    current = _waited_seconds()
    if current != waited:
        waited = current
        live = _live_cpu_seconds()
    return own + waited + live


def _smi(*args):
    try:
        return subprocess.run(
            ["nvidia-smi", *args, "--format=csv,noheader,nounits"], check=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2,
        ).stdout.strip()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ""


def _gpu_device(*, verified_scheduler=None):
    """Identify a single physical GPU without relying on CUDA ordinal remapping."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not re.fullmatch(rf"[0-9]+|{_GPU_UUID}", visible):
        return None
    if os.environ.get("SLURM_JOB_ID") and os.environ.get("PBS_JOBID"):
        return None
    if os.environ.get("SLURM_JOB_ID"):
        gpu = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
        if gpu:
            if not re.fullmatch(rf"[0-9]+|{_GPU_UUID}", gpu):
                return None
            # Slurm reports a node-wide ID. On a device-isolated node the
            # management tool can renumber the sole accessible card to zero.
            if gpu.isdigit() and (visible is not None or os.getenv("SLURM_GPUS_ON_NODE") == "1"):
                device = _smi("--query-gpu=index")
                if re.fullmatch(r"[0-9]+", device):
                    return device
                if device and gpu not in device.splitlines():
                    return None
            return gpu
        grant = os.environ.get("SLURM_GPUS_ON_NODE")
    elif os.environ.get("PBS_JOBID"):
        grant = os.environ.get("PBS_NGPUS")
        # A direct launch can verify the grant via qstat without exporting it.
        if grant is None and verified_scheduler == "pbs":
            grant = "1"
    else:
        return None
    if (grant and grant != "1") or (not grant and visible is None):
        return None
    if visible and re.fullmatch(_GPU_UUID, visible):
        return visible
    device = _smi("--query-gpu=index")
    if re.fullmatch(r"[0-9]+", device) and visible in (None, "0", device):
        return device
    return None


def gpu_monitor_device(*, verified_scheduler=None):
    """Require one identifiable GPU for a device trace."""
    device = _gpu_device(verified_scheduler=verified_scheduler)
    if device is None:
        raise RuntimeError("Cannot identify a unique allocated GPU for sampling")
    return device


def monitor_gpu(path, *, verified_scheduler=None):
    """Start a trace after require_allocation(cuda=True) verified the scheduler grant."""
    device = gpu_monitor_device(verified_scheduler=verified_scheduler)
    with path.open("x") as stream:
        return subprocess.Popen(["nvidia-smi", "--id", device, f"--loop-ms={GPU_SAMPLE_MS}",
                                 "--query-gpu=" + GPU_FIELDS, "--format=csv,noheader,nounits"],
                                stdout=stream, stderr=subprocess.DEVNULL)


def gpu_summary(path):
    """Reproduce the benchmark summary from a single-device CSV trace."""
    with path.open() as stream:
        rows = [r for r in csv.reader(stream, skipinitialspace=True) if r]
    if not rows or any(len(r) != 7 or r[:2] != rows[0][:2] for r in rows):
        raise ValueError("Missing or inconsistent GPU telemetry")
    busy = [float(r[2]) for r in rows]
    if any(not 0 <= v <= 100 for v in busy):
        raise ValueError("Invalid GPU utilization")
    return {"model": rows[0][0], "driver": rows[0][1], "samples": len(rows),
            "mean_pct": sum(busy) / len(busy), "peak_pct": max(busy),
            "peak_memory_mib": max(float(r[4]) for r in rows)}


def finish_gpu_trace(monitor, path):
    """Stop the sampler and reject a trace cut short by an early exit."""
    if monitor.poll() is not None:
        raise RuntimeError("GPU monitor exited before the workload finished")
    monitor.terminate()
    try:
        monitor.wait(timeout=10)
    except subprocess.TimeoutExpired:
        monitor.kill()
        monitor.wait()
        raise RuntimeError("GPU monitor did not stop in time") from None
    return gpu_summary(path)


def gpu_receipt(path, summary):
    """Map the trace to ledger fields without changing the historical summary schema."""
    with path.open() as stream:
        total = float(next(row for row in csv.reader(stream) if row)[5])
    fields = dict(gpu_model=summary["model"], gpu_avg_pct=summary["mean_pct"], gpu_peak_pct=summary["peak_pct"],
                  gpu_sample_ms=GPU_SAMPLE_MS, peak_vram_mib=summary["peak_memory_mib"], vram_mib=total)
    if summary["peak_pct"] > 0:
        fields["gpus_used"] = 1
    return fields


def _number(value):
    try:
        value = float(value)
    except ValueError:
        return None
    return value if 0 <= value < float("inf") else None


def _gpu_snapshot(device):
    query = _smi("--id", device, "--query-gpu=name,utilization.gpu,memory.used,memory.total")
    if "\n" in query:
        return None
    values = [value.strip() for value in query.split(",")]
    if len(values) != 4 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._+/()\-]{0,95}", values[0]):
        return None
    busy, used, total = map(_number, values[1:])
    if busy is not None and busy > 100:
        busy = None
    if used is not None and total is not None and used > total:
        used = None
    return values[0], busy, used, total


class ProcessUsage:
    """Measure elapsed time, CPU time, and best-effort resource peaks.

    CPU includes waited children and, on Linux with procfs, live descendants
    at both run boundaries. Linux RSS sums resident memory across the sampled
    tree, which can count shared pages more than once. Process
    and thread peaks include any runtime helpers present when sampled. GPU
    measurements are device-wide for a single scheduler-assigned device.
    """

    def __init__(self, *, gpu=False):
        self._gpu = gpu
        self._result = {}

    def __enter__(self):
        self._pid = os.getpid()
        self._stop = Event()
        self._sampler = None
        self._peaks = None
        self._gpu_result = {}
        self._busy_total = 0.0
        self._busy_count = 0
        self._result = {}
        self._start = perf_counter()
        self._cpu_start = tree_cpu_seconds()
        if sys.platform == "linux":
            self._sample_processes()
            thread = Thread(target=self._sample, name="rtn-resource-sampler", daemon=True)
            try:
                thread.start()
            except RuntimeError:
                pass
            else:
                self._sampler = thread
        return self

    def __exit__(self, *_):
        elapsed = perf_counter() - self._start
        cpu = max(0.0, tree_cpu_seconds() - self._cpu_start)
        self._stop.set()
        if self._sampler is not None:
            self._sampler.join()
        result = {"elapsed_s": elapsed, "cpu_s": cpu}
        if elapsed > 0:
            result["avg_cpus"] = cpu / elapsed
        if sys.platform == "linux":
            self._sample_processes()
        if self._peaks is not None:
            rss, processes, threads = self._peaks
            result.update(peak_ram_mib=rss, ram_metric="process_tree_rss_sum", processes=processes,
                          peak_threads=threads)
            if self._sampler is not None:
                result["ram_sample_ms"] = _SAMPLE_MS
        if self._busy_count:
            self._gpu_result["gpu_avg_pct"] = self._busy_total / self._busy_count
        self._result = {**result, **self._gpu_result}

    def summary(self):
        """Return the finished sample as a flat mapping of measured fields."""
        return self._result.copy()

    def _sample_processes(self):
        try:
            sample = _process_snapshot(self._pid)
        except OSError:
            return
        if sample is not None:
            self._peaks = tuple(map(max, self._peaks, sample)) if self._peaks is not None else sample

    def _sample(self):
        device = _gpu_device() if self._gpu and os.environ.get("RTN_EXTERNAL_GPU_MONITOR") != "1" else None
        while not self._stop.is_set():
            started = perf_counter()
            self._sample_processes()
            if device is not None:
                sample = _gpu_snapshot(device)
                if sample is None:
                    device = None
                else:
                    self._record_gpu(*sample)
            self._stop.wait(max(0, _SAMPLE_MS / 1000 - (perf_counter() - started)))

    def _record_gpu(self, model, busy, used, total):
        data = self._gpu_result
        if data.get("gpu_model", model) != model:
            return
        data.update(gpu_model=model, gpu_sample_ms=_SAMPLE_MS)
        if busy is not None:
            self._busy_total += busy
            self._busy_count += 1
            data["gpu_peak_pct"] = max(data.get("gpu_peak_pct", 0), busy)
            if busy > 0:
                data["gpus_used"] = 1
        if total is not None:
            data["vram_mib"] = total
        if used is not None:
            data["peak_vram_mib"] = max(data.get("peak_vram_mib", 0), used)
