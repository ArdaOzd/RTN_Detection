"""Scope spawned CPU workers to one fit or an explicit sequence of fits."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from threading import local

from rtn.runtime import spawn_environment


_state = local()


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
        from .compare import _worker_setup

        if self.pool is not None and size != self.size:
            if self.borrowers:
                raise RuntimeError("Cannot resize an active fit pool")
            self.close()
        if self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=size, initializer=_worker_setup,
                                            mp_context=multiprocessing.get_context("spawn"))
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
    # ProcessPoolExecutor starts children lazily on submit, even after the
    # first batch. Keep native caps in force throughout each borrowing period.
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
