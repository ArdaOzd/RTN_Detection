"""CPU limits and scoped process startup for RTN fitting."""

import os
import re
import socket
import sys
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from operator import index
from pathlib import Path
from threading import RLock


MAX_THREADS = 4
NATIVE_LIMITS = (
    'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS', 'GOTO_NUM_THREADS',
    'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS',
)
_FIT_LOCK = RLock()


def configure_native_environment():
    """Set native limits for entry points that own a fresh interpreter."""
    os.environ.update(dict.fromkeys(NATIVE_LIMITS, '1'))


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ''


def _positive(value):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _mount_path(value):
    return Path(re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), value))


def _cpu_mounts(proc):
    for line in _read(proc / 'mountinfo').splitlines():
        device, separator, filesystem = line.partition(' - ')
        fields = device.split()
        filesystem = filesystem.split()
        if not separator or len(fields) < 5 or len(filesystem) < 3:
            continue
        if filesystem[0] == 'cgroup2':
            yield 2, _mount_path(fields[3]), _mount_path(fields[4])
        elif filesystem[0] == 'cgroup' and 'cpu' in filesystem[2].split(','):
            yield 1, _mount_path(fields[3]), _mount_path(fields[4])


def _quota_limits(proc=Path('/proc/self'), cgroup_root=Path('/sys/fs/cgroup')):
    """Read the current process's cgroup and every visible parent quota."""
    mounts = tuple(_cpu_mounts(proc))
    for line in _read(proc / 'cgroup').splitlines():
        fields = line.split(':', 2)
        if len(fields) != 3:
            continue
        _, controllers, membership = fields
        version = 2 if not controllers else 1
        if version == 1 and 'cpu' not in controllers.split(','):
            continue
        membership = Path(membership)
        if not membership.is_absolute():
            continue
        candidates = [(root, mount) for kind, root, mount in mounts if kind == version]
        if not candidates:
            names = ('',) if version == 2 else ('cpu', 'cpu,cpuacct', 'cpuacct,cpu')
            candidates = [(Path('/'), cgroup_root / name) for name in names]
        for root, mount in candidates:
            # In a cgroup namespace Linux may report membership relative to the
            # mount's own root. Walk only parents inside the visible mount.
            relative = membership.relative_to(root) if membership.is_relative_to(root) else membership.relative_to('/')
            leaf = mount / relative
            for group in (leaf, *leaf.parents):
                if group != mount and not group.is_relative_to(mount):
                    break
                if version == 2:
                    values = _read(group / 'cpu.max').split()
                    if len(values) != 2:
                        continue
                    quota, period = values
                else:
                    quota = _read(group / 'cpu.cfs_quota_us')
                    period = _read(group / 'cpu.cfs_period_us')
                quota, period = _positive(quota), _positive(period)
                if quota and period:
                    yield max(1, quota // period)


def _scheduler_limits():
    pbs_grants = [_positive(os.environ.get(key)) for key in ('PBS_NCPUS', 'NCPUS')]
    pbs_grants = [grant for grant in pbs_grants if grant is not None]
    yield from pbs_grants
    pbs_nodefile = os.environ.get('PBS_NODEFILE')
    if pbs_nodefile:
        slots = [slot.lower().rstrip('.') for slot in _read(Path(pbs_nodefile)).split()]
        local_host = socket.gethostname().lower().rstrip('.')
        hosts = set(slots)
        short_host = local_host.split('.', 1)[0]
        aliases = {host for host in hosts if host.split('.', 1)[0] == short_host}
        local_slots = slots.count(local_host)
        if not local_slots and len(aliases) == 1:
            local_slots = slots.count(aliases.pop())
        # A one-node nodefile can list fewer MPI ranks than CPUs. A multinode
        # file can bound locally usable slots even when a grant is job-wide.
        if len(hosts) > 1 or (slots and not pbs_grants):
            yield max(1, local_slots)
        elif not slots and not pbs_grants:
            yield 1
    elif not pbs_grants:
        pbs_slots = _positive(os.environ.get('PBS_NP'))
        if os.environ.get('PBS_JOBID'):
            # PBS_NP can describe all hosts rather than a local allocation.
            nodes = _positive(os.environ.get('PBS_NUM_NODES'))
            yield (pbs_slots or 1) if nodes == 1 else 1
        elif pbs_slots:
            yield pbs_slots

    slurm_task = _positive(os.environ.get('SLURM_CPUS_PER_TASK'))
    slurm_node = _positive(os.environ.get('SLURM_CPUS_ON_NODE'))
    if slurm_task:
        yield slurm_task
    elif os.environ.get('SLURM_JOB_ID') and _positive(os.environ.get('SLURM_NTASKS')) != 1:
        yield 1
    if slurm_node:
        yield slurm_node


def _requested_threads(max_threads):
    if max_threads is None:
        max_threads = os.environ.get('MAX_THREADS', str(MAX_THREADS))
    if isinstance(max_threads, str):
        requested = _positive(max_threads)
    else:
        try:
            requested = index(max_threads)
        except TypeError:
            requested = None
    if not requested or requested < 1:
        raise ValueError('MAX_THREADS must be a positive integer')
    return requested


def fit_worker_count(max_threads=None):
    """Return the number of fit workers allowed within the whole-run CPU cap."""
    requested = _requested_threads(max_threads)
    host_cpus = os.cpu_count() or 1
    scheduler = list(_scheduler_limits())
    host_budget = host_cpus if scheduler else max(1, host_cpus - 1)
    limits = [requested, host_budget, *scheduler]
    if hasattr(os, 'sched_getaffinity'):
        try:
            limits.append(len(os.sched_getaffinity(0)))
        except OSError:
            pass
    limits.extend(_quota_limits())
    # A serial caller does the fit itself. A process pool also needs a CPU for
    # the coordinator, and small workloads can opt for direct serial fitting.
    return max(1, min(limits) - 1)


def exclusive_fit():
    """Serialize active RTN fits started from threads in the same interpreter."""
    return _FIT_LOCK


def native_thread_limiter():
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as error:
        raise RuntimeError(
            'RTN fitting requires threadpoolctl. Install it with python -m pip install threadpoolctl.'
        ) from error
    return threadpool_limits


@contextmanager
def single_native_thread():
    """Cap already-loaded libraries during a direct fit and restore their limits."""
    with _FIT_LOCK, native_thread_limiter()(limits=1):
        numexpr = sys.modules.get('numexpr')
        previous = numexpr.set_num_threads(1) if numexpr is not None else None
        try:
            yield
        finally:
            if numexpr is not None:
                numexpr.set_num_threads(previous)


@contextmanager
def spawn_environment():
    """Give a spawned worker scoped pre-import caps and an importable main spec."""
    with _FIT_LOCK:
        previous_env = {name: os.environ.get(name) for name in NATIVE_LIMITS}
        main = sys.modules['__main__']
        had_spec = hasattr(main, '__spec__')
        previous_spec = getattr(main, '__spec__', None)
        filename = getattr(main, '__file__', None)
        interactive = not had_spec or (previous_spec is None and (not filename or filename.startswith('<')))
        try:
            configure_native_environment()
            if interactive:
                # Spawn in Python 3.12 reads this attribute directly. All RTN
                # worker functions live in modules, so there is no cell to replay.
                main.__spec__ = ModuleSpec('__main__', loader=None)
            yield
        finally:
            if interactive:
                if had_spec:
                    main.__spec__ = previous_spec
                else:
                    del main.__spec__
            for name, value in previous_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
