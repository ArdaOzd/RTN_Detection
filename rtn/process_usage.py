"""Best-effort resource measurements for one analysis and its children."""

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
_GPU_UUID = r"GPU-[0-9a-fA-F-]+"


def _process_snapshot(pid, proc=Path("/proc")):
    """Sum observed RSS and threads using only the Linux descendant tree."""
    if not (proc / str(pid) / "task" / str(pid) / "children").is_file():
        return None
    pending = [(str(pid), None)]
    seen = set()
    rss = threads = processes = 0
    fields = {b"PPid", b"VmRSS", b"Threads"}
    while pending:
        current, parent = pending.pop()
        if current in seen:
            continue
        process = proc / current
        try:
            status = (process / "status").read_bytes().splitlines()
            values = dict(line.split(b":", 1) for line in status if line.partition(b":")[0] in fields)
            if parent is not None and values[b"PPid"].strip() != parent.encode("ascii"):
                continue
            resident = int(values[b"VmRSS"].split()[0])
            thread_count = int(values[b"Threads"])
        except (OSError, KeyError, ValueError, IndexError):
            continue
        seen.add(current)
        rss += resident
        threads += thread_count
        processes += 1
        try:
            for task in (process / "task").iterdir():
                try:
                    children = (task / "children").read_bytes().split()
                except OSError:
                    continue
                pending.extend((child.decode("ascii"), current) for child in children if child.isdigit())
        except OSError:
            continue
    if processes:
        return rss / 1024, processes, threads
    return None


def _cpu_time():
    own = process_time()
    if resource is None:
        return own
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own + children.ru_utime + children.ru_stime


def _smi(*args):
    try:
        return subprocess.run(
            ["nvidia-smi", *args, "--format=csv,noheader,nounits"], check=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2,
        ).stdout.strip()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ""


def _gpu_device():
    """Identify a single physical GPU without relying on CUDA ordinal remapping."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not re.fullmatch(rf"[0-9]+|{_GPU_UUID}", visible):
        return None
    if os.environ.get("SLURM_JOB_ID") and os.environ.get("PBS_JOBID"):
        return None
    if os.environ.get("SLURM_JOB_ID"):
        gpu = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
        if gpu:
            return gpu if re.fullmatch(rf"[0-9]+|{_GPU_UUID}", gpu) else None
        grant = os.environ.get("SLURM_GPUS_ON_NODE")
    elif os.environ.get("PBS_JOBID"):
        grant = os.environ.get("PBS_NGPUS")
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

    CPU time includes reaped children. Linux RSS sums resident memory across
    the sampled tree, which can count shared pages more than once. Process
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
        self._cpu_start = _cpu_time()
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
        cpu = max(0.0, _cpu_time() - self._cpu_start)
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
