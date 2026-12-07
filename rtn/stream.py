"""Plan bounded scratch usage and fit one reusable FITS row band at a time."""

import errno
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .data import load_centered_band
from .fit import initial_fitter, review_fits
from .screen import candidate_coordinates, screen_traces


DEFAULT_SCRATCH = 16 * 1024**3
NPY_OVERHEAD = 4096


@dataclass(frozen=True)
class StoragePlan:
    mode: str
    band_rows: int
    scratch_bytes: int
    first_pass_band_reads: int


def plan_storage(plan, *, mode='auto', scratch=None, max_scratch=DEFAULT_SCRATCH,
                 band_rows=None):
    """Check scratch before staging. Auto limits the full retained trace file."""
    if mode not in ('auto', 'retained', 'banded'):
        raise ValueError('Choose auto, retained, or banded storage')
    if max_scratch < 1:
        raise ValueError('Scratch budget must be positive')
    if band_rows is not None and band_rows < 1:
        raise ValueError('Row band must be positive')
    height, width, n_frames = plan.shape
    row_bytes = 8 * width * n_frames
    full_bytes = row_bytes * height + NPY_OVERHEAD
    available = min(max_scratch, disk_usage(scratch or gettempdir()).free)
    if mode == 'retained' or (mode == 'auto' and full_bytes <= available):
        if full_bytes > available:
            raise OSError(f'Retaining this ROI needs {full_bytes:,} scratch bytes; {available:,} available')
        retained_rows = min(height, plan.band_rows)
        return StoragePlan('retained', retained_rows, full_bytes, 1)
    max_rows = (available - NPY_OVERHEAD) // row_bytes
    if max_rows < 1:
        minimum = row_bytes + NPY_OVERHEAD
        raise OSError(f'One FITS row band needs {minimum:,} scratch bytes; {available:,} available')
    rows = min(height, max_rows, band_rows if band_rows is not None else height)
    return StoragePlan('banded', rows, rows * row_bytes + NPY_OVERHEAD,
                       (height + rows - 1) // rows)


@dataclass
class BandedRun:
    statistics: np.ndarray
    rms: np.ndarray
    critical: np.ndarray
    fits: tuple
    seconds: dict
    band_reads: int


def _open_band(filename, shape):
    traces = np.lib.format.open_memmap(filename, mode='w+', dtype=np.float64, shape=shape)
    if hasattr(os, 'posix_fallocate'):
        try:
            with filename.open('r+b') as file:
                os.posix_fallocate(file.fileno(), 0, filename.stat().st_size)
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
    return traces


def _set_band_origin(fitted, coords, top):
    # The worker reads band-local rows. Keep result and fallback coordinates
    # identical before comparing them in a global pass.
    for (result, fallbacks), (y, x) in zip(fitted, coords, strict=True):
        coordinate = (int(y) + top, int(x))
        for choice in (result, *fallbacks.values()):
            choice['idx'] = coordinate


def run_banded(plan, storage, camera, *, scratch=None, seed, max_threads=None,
               candidate_cap=1_000_000, batch_size=32):
    """Retain the spatial summaries and cached fits, never a full temporal cube."""
    height, width, n_frames = plan.shape
    stats = np.empty((height, width))
    rms = np.empty_like(stats)
    rng = np.random.Generator(np.random.PCG64(seed))
    shape = (storage.band_rows, width, n_frames)
    seconds = Counter(read_and_preprocess=0., screen=0., fit_and_review=0.)
    band_reads = 0
    capped = candidate_cap is not None and candidate_cap < height * width
    bands = [slice(top, min(top + storage.band_rows, height))
             for top in range(0, height, storage.band_rows)]
    diagnostics = Counter()
    fitted = []
    with TemporaryDirectory(prefix='rtn-band-', dir=scratch) as directory:
        path = Path(directory) / 'traces.npy'
        stack = SimpleNamespace(filename=path, traces=_open_band(path, shape))
        with initial_fitter(stack, camera, max_threads=max_threads, batch_size=batch_size) as fit:
            def read(rows):
                nonlocal band_reads
                started = perf_counter()
                traces, band_rms = load_centered_band(plan, rows, out=stack.traces[:rows.stop - rows.start])
                seconds['read_and_preprocess'] += perf_counter() - started
                band_reads += 1
                return traces, band_rms

            def fit_band(rows, coords):
                started = perf_counter()
                batch, reasons = fit(coords)
                _set_band_origin(batch, coords, rows.start)
                diagnostics.update(reasons)
                seconds['fit_and_review'] += perf_counter() - started
                return batch

            for rows in bands:
                traces, rms[rows] = read(rows)
                started = perf_counter()
                stats[rows], critical = screen_traces(
                    traces, rng=rng, block_pixels=max(1, plan.working_bytes // (32 * n_frames))
                )
                seconds['screen'] += perf_counter() - started
                if not capped:
                    coords = candidate_coordinates(stats[rows], critical[-1], cap=None)
                    fitted.extend(fit_band(rows, coords))

            if capped:
                # Selection needs the final eligible count. Use the already resident last
                # band first, then reload only bands containing selected coordinates.
                selected = candidate_coordinates(stats, critical[-1], cap=candidate_cap, seed=seed ^ 1)
                fitted = [None] * len(selected)
                ordered_indices = np.argsort(selected[:, 0], kind='stable')
                by_row = selected[ordered_indices]
                for rows in (bands[-1], *bands[:-1]):
                    begin, end = np.searchsorted(by_row[:, 0], [rows.start, rows.stop])
                    if begin == end:
                        continue
                    if rows is not bands[-1]:
                        read(rows)
                    local = by_row[begin:end].copy()
                    local[:, 0] -= rows.start
                    for index, result in zip(ordered_indices[begin:end], fit_band(rows, local), strict=True):
                        fitted[index] = result

            workers = fit.workers
        del traces, fit, stack

    started = perf_counter()
    results, changed, initial, rounds = review_fits(fitted)
    seconds['fit_and_review'] += perf_counter() - started
    return BandedRun(stats, rms, critical, (results, changed, initial, rounds, diagnostics, workers),
                     dict(seconds), band_reads)
