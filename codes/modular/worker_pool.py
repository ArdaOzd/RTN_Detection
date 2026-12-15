"""Scope spawned CPU workers to one fit or an explicit sequence of fits."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from threading import local

from rtn.runtime import spawn_environment


_state = local()


def _start_worker(ready):
    from .compare import _worker_setup

    _worker_setup()
    ready.wait(timeout=60)


class _PoolScope:
    def __init__(self):
        self.pid = os.getpid()
        self.pool = None
        self.size = 0
        self.borrowers = 0

    def close(self):
        if self.pool is not None and self.pid == os.getpid():
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def acquire(self, size):
        if self.pool is not None and size != self.size:
            if self.borrowers:
                raise RuntimeError("Cannot resize an active fit pool")
            self.close()
        if self.pool is None:
            # Sparse GPU diagnostics may otherwise defer spawning until a burst in
            # refinement, when the original named semaphores may no longer exist.
            # The barrier keeps the first worker from consuming every startup task.
            ctx = multiprocessing.get_context("spawn")
            self.pool = ProcessPoolExecutor(max_workers=size, initializer=_start_worker,
                                            initargs=(ctx.Barrier(size),), mp_context=ctx)
            try:
                probes = [self.pool.submit(os.getpid) for _ in range(size)]
                for probe in probes:
                    probe.result(timeout=90)
            except BaseException:
                self.close()
                raise
            self.size = size
        return self.pool


@contextmanager
def reuse_fit_pool():
    """Keep workers warm until the outermost scope in this thread exits."""
    previous = getattr(_state, "scope", None)
    if previous is not None and previous.pid == os.getpid():
        yield
        return
    scope = _state.scope = _PoolScope()
    try:
        yield
    finally:
        _state.scope = previous
        scope.close()


@contextmanager
def fit_pool(size):
    """Borrow spawned workers, or yield None for a serial or empty stage."""
    if size < 0:
        raise ValueError("Fit pool size cannot be negative")
    if size == 0:
        yield None
        return
    # Apply native caps before any child imports its numerical dependencies.
    with spawn_environment(), reuse_fit_pool():
        scope = _state.scope
        pool = scope.acquire(size)
        scope.borrowers += 1
        try:
            yield pool
        except BaseException:
            # A caller may catch a failed fit and continue in the same scope.
            if scope.borrowers == 1:
                scope.close()
            raise
        finally:
            scope.borrowers -= 1
