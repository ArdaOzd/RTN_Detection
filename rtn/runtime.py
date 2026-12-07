"""Resource limits used by the notebook and batch analysis entry points."""

import os
import socket
from pathlib import Path


NATIVE_LIMITS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)


def configure_native_environment():
    """Set native limits before numerical imports and process creation."""
    for key in NATIVE_LIMITS:
        os.environ[key] = "1"


def _limit_from_file(path):
    try:
        return path.read_text().split()
    except OSError:
        return []


def _quota_limits():
    """Yield effective Linux cgroup quotas visible in the current namespace."""
    for line in _limit_from_file(Path('/proc/self/cgroup')):
        _, controllers, relative = line.split(':', 2)
        if controllers == '':
            root = Path('/sys/fs/cgroup')
            current = root / relative.lstrip('/')
            for path in (current, *current.parents):
                values = _limit_from_file(path / 'cpu.max')
                if len(values) == 2 and values[0] != 'max':
                    yield max(int(values[0]) // int(values[1]), 1)
                if path == root:
                    break
        elif 'cpu' in controllers.split(','):
            for mount in ('cpu', 'cpu,cpuacct', 'cpuacct,cpu'):
                root = Path('/sys/fs/cgroup') / mount
                current = root / relative.lstrip('/')
                for path in (current, *current.parents):
                    quota = _limit_from_file(path / 'cpu.cfs_quota_us')
                    period = _limit_from_file(path / 'cpu.cfs_period_us')
                    if quota and period and int(quota[0]) > 0:
                        yield max(int(quota[0]) // int(period[0]), 1)
                    if path == root:
                        break


def fit_worker_count(max_threads=None):
    """Apply the user cap, scheduler grant, affinity, and cgroup CPU quota."""
    requested = int(os.environ.get('MAX_THREADS', '4') if max_threads is None else max_threads)
    if requested < 1:
        raise ValueError('MAX_THREADS must be a positive integer')
    limits = [requested, os.cpu_count() or 1]
    if hasattr(os, 'sched_getaffinity'):
        limits.append(len(os.sched_getaffinity(0)))
    scheduler = {}
    for key in ('PBS_NCPUS', 'NCPUS', 'SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE'):
        value = os.environ.get(key)
        if value and value.isdecimal() and int(value) > 0:
            scheduler[key] = int(value)
    limits.extend(scheduler.values())
    # With a declared NCPUS, the slots in PBS_NODEFILE are MPI processes,
    # which may be fewer than the CPU grant. Use them only as a fallback.
    if os.environ.get('PBS_NODEFILE') and not scheduler.keys() & {'PBS_NCPUS', 'NCPUS'}:
        slots = _limit_from_file(Path(os.environ['PBS_NODEFILE']))
        host = socket.gethostname().split('.')[0]
        if slots:
            local_slots = sum(slot.split('.')[0] == host for slot in slots)
            if local_slots:
                limits.append(local_slots)
            elif len(set(slots)) == 1:
                limits.append(len(slots))
            else:
                limits.append(1)
    return min(*limits, *_quota_limits())
