"""Deterministic per-pixel histogram fitting and global covariance review."""

import multiprocessing
import warnings
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from functools import partial

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from .models import gaussian_1, gaussian_3, gaussian_5

from .runtime import (
    exclusive_fit, fit_worker_count, native_thread_limiter, single_native_thread, spawn_environment,
)


FIT_STARTS = {'c4': (30, 25, 20, 15), 'c5': (70, 42, 25, 15, 12)}
FIT_FAMILIES = {1: ('1g',), 3: ('1g', '3g'), 5: ('1g', '3g', '5g')}
DOWNGRADE = {'2g': 1, '3g': 1, '5g': 3}
CENTER_MEAN = {'2g': 2, '3g': 2, '5g': 4}
MODELS = {'1g': gaussian_1, '2g': gaussian_3, '3g': gaussian_3, '5g': gaussian_5}


def _legacy_histogram(data):
    first, last = np.min(data), np.max(data)
    edges = np.arange(first - 0.5, last + 0.5, 1.0)
    if len(edges) < 2:
        edges = np.linspace(first, last, 20)
    bin_count = len(edges) - 1
    # Search the small sorted bin edge vector once. The last edge is inclusive.
    indices = np.searchsorted(edges, data, side='right') - 1
    indices[data == edges[-1]] = bin_count - 1
    inside = (indices >= 0) & (indices < bin_count)
    counts = np.bincount(indices[inside], minlength=bin_count)
    return edges, counts


def _fit_pixel(data, camera, levels, lr=0):
    """Return the best result per requested component cap and solver diagnostics."""
    if not np.all(np.isfinite(data)):
        return {}, Counter({'nonfinite_trace': 1}), None
    if np.min(data) == np.max(data):
        return {}, Counter({'constant_trace': 1}), None
    edges, counts = _legacy_histogram(data)
    width = edges[1] - edges[0]
    scale = np.sum(counts) * width
    if not np.isfinite(scale) or scale <= 0:
        return {}, Counter({'degenerate_histogram': 1}), edges
    x = 0.5 * (edges[:-1] + edges[1:])
    y = counts / scale
    sigma = np.sqrt(counts + 1) / scale
    median = np.median(data)
    maximum = np.max(data)
    dx = np.mean(np.diff(x)) if len(x) > 1 else 1.0
    initial_std, min_std, max_shift = (4.5, 3.0, 50) if camera == 'c4' else (3.0, 2.0, 100)
    min_shift, max_std = 8, 25.0
    diagnostics = Counter()
    solved = {}

    def solve(name, start, lower, upper, maxfev=100_000):
        key = (name, tuple(start), tuple(lower), tuple(upper))
        if key in solved:
            return solved[key]
        if np.any(np.asarray(start) < lower) or np.any(np.asarray(start) > upper):
            diagnostics[(name, 'infeasible_start')] += 1
            solved[key] = None
            return None
        func = MODELS[name]
        fixed_grid = partial(func, dx=dx)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', OptimizeWarning)
                params, covariance = curve_fit(fixed_grid, x, y, p0=start, bounds=(lower, upper),
                                               sigma=sigma, maxfev=maxfev)
            if caught:
                diagnostics[(name, 'solver_warning')] += len(caught)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            diagnostics[(name, type(error).__name__)] += 1
            solved[key] = None
            return None
        if name == '5g' and params[6] < params[5]:
            # Keep the C5 notebook's historical parameter and covariance layout
            # because it also affects the score and later downgrade decisions.
            params[[5, 6]] = params[[6, 5]]
            covariance[6] = covariance[5]
        sse = np.sum((y - fixed_grid(x, *params)) ** 2)
        if not np.isfinite(sse):
            diagnostics[(name, 'nonfinite_score')] += 1
            solved[key] = None
            return None
        with np.errstate(divide='ignore'):
            log_term = len(x) * np.log(sse / len(x))
        aic = 2 * len(start) + log_term
        bic = len(start) * np.log(len(x)) + log_term
        solved[key] = (params, covariance, sse, aic, bic, func)
        return solved[key]

    one = solve('1g', [1., median, initial_std], [0.999, median - 5, min_std], [1., median + 5, max_std])
    if one is None:
        return {}, diagnostics, edges
    winners = {}
    max_level = max(levels)
    for shift in FIT_STARTS[camera][:1 if max_level == 1 else None]:
        alternatives = {'1g': one}
        if max_level == 2 and camera == 'c4':
            left_start, left_upper = (0.001, 0.005) if lr > 0 else (0.2, 0.33)
            right_start, right_upper = (0.001, 0.005) if lr < 0 else (0.2, 0.33)
            alternatives['2g'] = solve('2g', [left_start, right_start, median, shift, initial_std],
                                       [-0.01, -0.01, median - 5, min_shift, min_std],
                                       [left_upper, right_upper, median + 5, max_shift, max_std])
        if max_level >= 3:
            alternatives['3g'] = solve('3g', [0.2, 0.2, median, shift, initial_std],
                                       [0, 0, median - 5, min_shift, min_std],
                                       [0.33, 0.33, median + 5, max_shift, max_std])
        if max_level == 5:
            start = (maximum - 1) / 2 if maximum < 2 * shift else shift
            if start < min_shift:
                start = min_shift + 3
            if start < 15:
                start = 18
            alternatives['5g'] = solve('5g', [0.05, 0.05, 0.10, 0.10, median, start, start * 2, initial_std],
                                       [0, 0, 0, 0, median - 5, min_shift, min_shift, min_std],
                                       [0.20, 0.20, 0.20, 0.20, median + 5, max_shift, max_shift, max_std],
                                       maxfev=1_000_000)
        for level in levels:
            families = FIT_FAMILIES.get(level, ('1g', '2g') if camera == 'c4' else ('1g',))
            accepted = {name: alternatives[name] for name in families if alternatives[name] is not None}
            if not accepted:
                continue
            scores = {name: accepted[name][2] if name in accepted else np.inf for name in families}
            best_model = min(scores, key=scores.get)
            previous = winners.get(level)
            if previous is None or scores[best_model] < previous['sse'][previous['best_model']]:
                winners[level] = dict(accepted, sse=scores, best_model=best_model, shift=shift)
    return winners, diagnostics, edges


def _failed_result(diagnostics):
    reason = next(iter(diagnostics), 'no_accepted_fit')
    if isinstance(reason, tuple):
        reason = '.'.join(reason)
    return {'best_model': 'failed', 'sse': {}, 'shift': None, 'failure_reason': reason}


def fit_gaussians_compare(data, camera, n_comp=None, plot=True, print_flag=False, lr=0):
    """Fit one trace with the same model families and tuple layout as the notebooks."""
    level = (3 if camera == 'c4' else 5) if n_comp is None else n_comp
    allowed = (1, 2, 3) if camera == 'c4' else (1, 2, 3, 5)
    if camera not in FIT_STARTS or level not in allowed:
        raise ValueError('Unsupported camera or component count')
    data = np.asarray(data)
    with single_native_thread():
        winners, diagnostics, edges = _fit_pixel(data, camera, (level,), lr)
    result = winners[level] if level in winners else _failed_result(diagnostics)
    model = result['best_model']
    if print_flag:
        print(result['sse'])
        if diagnostics:
            print('Fit diagnostics', dict(diagnostics))
    if plot and model != 'failed':
        import matplotlib.pyplot as plt

        figure, (hist, trace) = plt.subplots(1, 2, figsize=(20, 6))
        hist.hist(data, bins=edges, density=True, alpha=0.6, edgecolor='black')
        fine = np.linspace(np.min(data), np.max(data), 1000)
        params, _, _, _, _, func = result[model]
        hist.plot(fine, func(fine, *params, dx=1.0), label=f'Best fit: {model}')
        hist.set(xlabel='Data', ylabel='Density')
        hist.legend()
        trace.scatter(np.arange(len(data)), data, alpha=0.7)
        trace.set(xlabel='Index', ylabel='Data value')
        figure.tight_layout()
        plt.show()
    return result, model


def _initialize_worker(trace_file):
    global _worker_traces, _worker_limits
    # The spawned interpreter also inherits all pre-import environment caps.
    _worker_limits = native_thread_limiter()(limits=1)
    _worker_traces = np.load(trace_file, mmap_mode='r')


def _fit_batch(traces, coords, camera):
    results = []
    diagnostics = Counter()
    initial = 3 if camera == 'c4' else 5
    levels = (1, 3) if camera == 'c4' else (1, 3, 5)
    for row, col in coords:
        winners, reasons, _ = _fit_pixel(traces[row, col], camera, levels)
        diagnostics.update(reasons)
        result = winners[initial] if initial in winners else _failed_result(reasons)
        needed = {}
        model = result['best_model']
        while model in DOWNGRADE:
            lower = DOWNGRADE[model]
            fallback = winners.get(lower)
            if fallback is None:
                break
            needed[lower] = fallback
            model = fallback['best_model']
        coord = (int(row), int(col))
        for choice in (result, *needed.values()):
            choice['idx'] = coord
            if choice['best_model'] != 'failed':
                model_fit = choice[choice['best_model']]
                with np.errstate(invalid='ignore'):
                    choice['errors'] = np.sqrt(np.diag(model_fit[1]))
        results.append((result, needed))
    return results, diagnostics


def _worker_batch(coords, camera):
    return _fit_batch(_worker_traces, coords, camera)


class _InitialFitter:
    def __init__(self, stack, camera, worker_limit, batch_size):
        self.stack = stack
        self.camera = camera
        self.worker_limit = worker_limit
        self.batch_size = batch_size
        self.pool = None
        self.workers = 1

    def __call__(self, coordinates):
        with exclusive_fit():
            return self._collect(coordinates)

    def _collect(self, coordinates):
        size = len(coordinates)
        fitted = [None] * size
        diagnostics = Counter()
        if not size:
            return fitted, diagnostics
        batches = iter(range(0, size, self.batch_size))
        workers = min(self.worker_limit, (size + self.batch_size - 1) // self.batch_size)
        if workers == 1:
            with single_native_thread():
                for start in batches:
                    batch, reasons = _fit_batch(self.stack.traces, coordinates[start:start + self.batch_size], self.camera)
                    fitted[start:start + len(batch)] = batch
                    diagnostics.update(reasons)
            return fitted, diagnostics

        if self.pool is None:
            # Fail in the caller with an installation hint before spawning.
            native_thread_limiter()
            self.pool = ProcessPoolExecutor(
                max_workers=self.worker_limit, mp_context=multiprocessing.get_context('spawn'),
                initializer=_initialize_worker, initargs=(self.stack.filename,),
            )
        self.workers = max(self.workers, workers)
        pending = {}
        while True:
            # submit() can spawn a child at any point in the lifetime of the pool.
            with spawn_environment():
                while len(pending) < 2 * workers:
                    start = next(batches, None)
                    if start is None:
                        break
                    future = self.pool.submit(_worker_batch, coordinates[start:start + self.batch_size], self.camera)
                    pending[future] = start
            if not pending:
                break
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                start = pending.pop(future)
                batch, reasons = future.result()
                fitted[start:start + len(batch)] = batch
                diagnostics.update(reasons)
        return fitted, diagnostics

    def close(self):
        with exclusive_fit():
            if self.pool is not None:
                self.pool.shutdown(cancel_futures=True)


def _fitter_workers(camera, max_threads, batch_size, candidate_count):
    if camera not in FIT_STARTS or batch_size < 1:
        raise ValueError('Select a supported camera and a positive fit batch size')
    workers = fit_worker_count(max_threads)
    if candidate_count is not None:
        workers = min(workers, max(1, (candidate_count + batch_size - 1) // batch_size))
    return workers


@contextmanager
def initial_fitter(stack, camera, *, max_threads=None, batch_size=32, candidate_count=None):
    """Reuse a fit pool across ordered batches and return cached fit alternatives.

    A caller using a writable scratch band must finish writing it before calling
    the fitter. Each call finishes all reads before returning, so the next band
    can then overwrite the same file. `fit.workers` records the largest dispatch.
    """
    workers = _fitter_workers(camera, max_threads, batch_size, candidate_count)
    fitter = _InitialFitter(stack, camera, workers, batch_size)
    try:
        yield fitter
    finally:
        fitter.close()


def _fit_all(stack, coords, camera, workers, batch_size):
    fitter = _InitialFitter(stack, camera, workers, batch_size)
    try:
        return fitter(coords)
    finally:
        fitter.close()


def fit_candidates(stack, coords, camera, *, max_threads=None, batch_size=32):
    """Fit pixel batches and apply each covariance review over the entire candidate set."""
    workers = _fitter_workers(camera, max_threads, batch_size, len(coords))
    fitted, diagnostics = _fit_all(stack, coords, camera, workers, batch_size)
    return *review_fits(fitted), diagnostics, workers


def review_fits(fitted):
    """Run the global correction over all cached fits in coordinate order."""
    results = [result for result, _ in fitted]
    initial_counts = Counter(result['best_model'] for result in results)
    changed = {}
    rounds = []
    for _ in range(100):
        thresholds, updates = _review_round(results, fitted)
        rounds.append((thresholds, tuple(result['idx'] for _, result in updates)))
        for index, result in updates:
            results[index] = result
            changed[result['idx']] = result
        if len(updates) < 10:
            break
    return results, changed, initial_counts, rounds


def _review_round(results, fitted):
    groups = defaultdict(list)
    for index, result in enumerate(results):
        if 'errors' in result:
            groups[result['best_model']].append(index)
    thresholds = {}
    updates = []
    for model, indices in groups.items():
        errors = np.array([results[index]['errors'] for index in indices])
        with np.errstate(invalid='ignore'):
            threshold = np.median(errors, axis=0) + 3 * np.std(errors, axis=0)
        thresholds[model] = threshold
        if model not in DOWNGRADE:
            continue
        parameters = np.array([results[index][model][0] for index in indices])
        eligible = np.arange(parameters.shape[1]) != CENTER_MEAN[model]
        invalid = np.any(errors > threshold, axis=1)
        invalid |= np.any(errors[:, eligible] > 0.20 * np.abs(parameters[:, eligible]), axis=1)
        for index, reject in zip(indices, invalid):
            fallback = fitted[index][1].get(DOWNGRADE[model])
            if reject and fallback is not None:
                updates.append((index, fallback))
    return thresholds, updates
