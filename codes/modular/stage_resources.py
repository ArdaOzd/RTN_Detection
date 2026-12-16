"""Per-stage wall, process-tree CPU and resident-memory measurements."""

import os
import resource
import sys
import threading
import time
from typing import NamedTuple

from rtn.process_usage import linux_memory, linux_tree_available, tree_cpu_seconds


_SAMPLE_SECONDS = 1.0


def _linux_process_tree(root, *, root_only=False):
    rss = pss = processes = threads = 0
    pss_available = True
    for prefix, (resident, thread_count) in linux_memory(root, root_only=root_only):
        rss += resident
        processes += 1
        threads += thread_count
        try:
            lines = (prefix / "smaps_rollup").read_bytes().splitlines()
            pss += next(int(line.split()[1]) * 1024 for line in lines if line.startswith(b"Pss:"))
        except (OSError, StopIteration, ValueError, IndexError):
            pss_available = False
    if processes:
        return rss, pss if pss_available else None, processes, threads
    return None


class _Sample(NamedTuple):
    stamp: float
    rss: int
    pss: int | None
    processes: int
    threads: int
    root_only: bool = False


class Resources:
    """Sample process-tree RSS and Linux PSS roughly once per second.

    CPU includes waited children and, on Linux with procfs, live descendants
    at each stage boundary. Process/thread peaks include runtime helpers.
    If Linux omits task children, root_process_* records just the analyzer.
    CUDA metrics are allocator peaks.
    """

    def __init__(self):
        self.started = self.last_wall = time.perf_counter()
        self.start_cpu = self.last_cpu = tree_cpu_seconds()
        self.stages = {}
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop.is_set():
            started = time.perf_counter()
            if sys.platform.startswith("linux"):
                root = os.getpid()
                root_only = not linux_tree_available(root)
                sample = _linux_process_tree(root, root_only=root_only)
                if sample is not None:
                    self.samples.append(_Sample(started, *sample, root_only))
            self.stop.wait(max(0, _SAMPLE_SECONDS - (time.perf_counter() - started)))

    def mark(self, stage):
        now = time.perf_counter()
        # A disappearing child or a tick rounding change can briefly lower a snapshot.
        cpu = max(self.last_cpu, tree_cpu_seconds())
        self.stages[stage] = {
            "wall_seconds": now - self.last_wall,
            "cpu_seconds": cpu - self.last_cpu,
            **self._memory(self.last_wall, now),
        }
        self.last_wall, self.last_cpu = now, cpu

    def _memory(self, start, stop):
        window = [sample for sample in self.samples if start <= sample.stamp <= stop]
        result = {}
        for scope, root_only in (("process_tree", False), ("root_process", True)):
            samples = [s for s in window if s.root_only == root_only]
            if root_only and not samples:
                continue
            # A different scope or missing PSS ends the preceding valid interval.
            byte_seconds = duration = 0.0
            for i, sample in enumerate(window):
                if sample.root_only == root_only and sample.pss is not None:
                    end = window[i + 1].stamp if i + 1 < len(window) else stop
                    duration += end - sample.stamp
                    byte_seconds += sample.pss * (end - sample.stamp)
            result.update({
                f"{scope}_sample_count": len(samples),
                f"{scope}_sample_interval_seconds": _SAMPLE_SECONDS if sys.platform.startswith("linux") else None,
                f"{scope}_peak_rss_bytes": max((s.rss for s in samples), default=None),
                f"{scope}_peak_pss_bytes": max((s.pss for s in samples if s.pss is not None), default=None),
                f"{scope}_mean_pss_bytes": byte_seconds / duration if duration else None,
                f"{scope}_pss_sampled_seconds": duration,
                f"{scope}_peak_processes": max((s.processes for s in samples), default=None),
                f"{scope}_peak_threads": max((s.threads for s in samples), default=None),
            })
        return result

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
            "cpu_seconds": max(self.last_cpu, tree_cpu_seconds()) - self.start_cpu,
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
