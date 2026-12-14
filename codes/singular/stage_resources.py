"""Per-stage wall, process-tree CPU and resident-memory measurements."""

import os
import resource
import sys
import threading
import time
from pathlib import Path


def _cpu_seconds():
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def _linux_process_tree(root):
    pending = [root]
    seen = set()
    rss = pss = 0
    pss_available = True
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        prefix = Path("/proc") / str(pid)
        try:
            lines = (prefix / "status").read_text().splitlines()
            rss += next(int(line.split()[1]) * 1024 for line in lines if line.startswith("VmRSS:"))
        except (OSError, StopIteration):
            continue
        try:
            lines = (prefix / "smaps_rollup").read_text().splitlines()
            pss += next(int(line.split()[1]) * 1024 for line in lines if line.startswith("Pss:"))
        except (OSError, StopIteration):
            pss_available = False
        for children in (prefix / "task").glob("*/children"):
            try:
                pending.extend(int(value) for value in children.read_text().split())
            except OSError:
                continue
    return rss, pss if pss_available else None


class Resources:
    """Sample process-tree RSS and Linux PSS roughly once per second.

    CPU stage usage includes exited child processes. A live worker's user/sys time
    only appears in this accounting after it exits. CUDA metrics are allocator peaks.
    """

    def __init__(self):
        self.started = self.last_wall = time.perf_counter()
        self.start_cpu = self.last_cpu = _cpu_seconds()
        self.stages = {}
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop.is_set():
            if sys.platform.startswith("linux"):
                self.samples.append((time.perf_counter(), *_linux_process_tree(os.getpid())))
            self.stop.wait(1.0)

    def mark(self, stage):
        now = time.perf_counter()
        cpu = _cpu_seconds()
        self.stages[stage] = {
            "wall_seconds": now - self.last_wall,
            "cpu_seconds": cpu - self.last_cpu,
            **self._memory(self.last_wall, now),
        }
        self.last_wall, self.last_cpu = now, cpu

    def _memory(self, start, stop):
        window = [(rss, pss) for stamp, rss, pss in self.samples if start <= stamp <= stop]
        return {
            "process_tree_sample_count": len(window),
            "process_tree_peak_rss_bytes": max((rss for rss, _ in window), default=None),
            "process_tree_peak_pss_bytes": max((pss for _, pss in window if pss is not None), default=None),
        }

    def summary(self):
        now = time.perf_counter()
        rss_scale = 1 if sys.platform == "darwin" else 1024
        torch = sys.modules.get("torch")
        cuda = None
        if torch is not None and torch.cuda.is_initialized():
            cuda = {
                "device": torch.cuda.get_device_name(),
                "max_allocated_bytes": torch.cuda.max_memory_allocated(),
                "max_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        return {
            "wall_seconds": now - self.started,
            "cpu_seconds": _cpu_seconds() - self.start_cpu,
            "cpu_affinity_count": len(affinity) if affinity is not None else None,
            "own_high_water_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale,
            "child_high_water_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * rss_scale,
            "cuda_allocator": cuda,
            "stages": self.stages,
            **self._memory(self.started, now),
        }

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
