"""Predictive scores for unit-variance noise kernels on 1-ADU histograms."""

from math import gamma, pi, sqrt

import numpy as np
from scipy.special import expit, gammaincc, ndtr, stdtr


KERNELS = ("gaussian", "student8", "student30", "student60", "logistic", "power18", "power22")
_STUDENT = {"student8": 8, "student30": 30, "student60": 60}
_POWER = {
    name: (shape, sqrt(gamma(1 / shape) / gamma(3 / shape)))
    for name, shape in (("power18", 1.8), ("power22", 2.2))
}
_LOGISTIC_SCALE = sqrt(3) / pi
_BATCH_BINS = 262_144


def cdf(z, kernel):
    """Standard CDF with a directly evaluated negative tail."""
    z = np.asarray(z, dtype=np.float64)
    if kernel == "gaussian":
        return ndtr(z)
    if kernel in _STUDENT:
        df = _STUDENT[kernel]
        return stdtr(df, z * sqrt(df / (df - 2)))
    if kernel == "logistic":
        return expit(z / _LOGISTIC_SCALE)
    if kernel in _POWER:
        shape, scale = _POWER[kernel]
        tail = 0.5 * gammaincc(1 / shape, (np.abs(z) / scale) ** shape)
        return np.where(z < 0, tail, 1 - tail)
    raise ValueError(f"Unknown noise kernel {kernel!r}")


def pdf(z, kernel):
    """Standard density, with variance one for every kernel."""
    z = np.asarray(z, dtype=np.float64)
    if kernel == "gaussian":
        return np.exp(-0.5 * z**2) / sqrt(2 * pi)
    if kernel in _STUDENT:
        df = _STUDENT[kernel]
        norm = gamma((df + 1) / 2) / (sqrt(pi * (df - 2)) * gamma(df / 2))
        return norm * np.exp(-0.5 * (df + 1) * np.log1p(z**2 / (df - 2)))
    if kernel == "logistic":
        tail = expit(-np.abs(z) / _LOGISTIC_SCALE)
        return tail * (1 - tail) / _LOGISTIC_SCALE
    if kernel in _POWER:
        shape, scale = _POWER[kernel]
        norm = shape / (2 * scale * gamma(1 / shape))
        return norm * np.exp(-((np.abs(z) / scale) ** shape))
    raise ValueError(f"Unknown noise kernel {kernel!r}")


def _components(params):
    """Yield the central component and each pair of displaced components."""
    if params.ndim != 2 or params.shape[1] < 2 or (params.shape[1] - 2) % 3:
        raise ValueError("Expected center, common SD and zero or more (shift, left, right) triples")
    if not np.isfinite(params).all() or np.any(params[:, 1] <= 0):
        raise ValueError("Expected finite parameters with positive SD")
    center = params[:, 0]
    left, right = params[:, 3::3], params[:, 4::3]
    middle = 1 - (left + right).sum(axis=1)
    if np.any(left < 0) or np.any(right < 0) or np.any(middle < -1e-14):
        raise ValueError("Mixture weights must be nonnegative and sum to one")
    yield center, np.maximum(middle, 0)
    for shift, wl, wr in zip(params[:, 2::3].T, left.T, right.T):
        yield center - shift, wl
        yield center + shift, wr


def mass(x, params, kernel):
    """Integrate each unit bin on an arbitrary row-by-bin grid.

    Each parameter row contains center, common SD, then any number of
    (shift, left weight, right weight) triples. The center gets the balance.
    """
    x = np.asarray(x, dtype=np.float64)
    params = np.asarray(params, dtype=np.float64)
    if x.ndim != 2 or params.ndim != 2 or len(x) != len(params):
        raise ValueError("Expected one parameter row per bin grid")
    result = np.zeros_like(x)
    for center, weight in _components(params):
        distance = np.abs(x - center[:, None])
        sd = params[:, 1, None]
        # Reflect each bin about this component's center to avoid 1 minus 1.
        upper = cdf((0.5 - distance) / sd, kernel)
        lower = cdf((-0.5 - distance) / sd, kernel)
        result += weight[:, None] * (upper - lower)
    return result


def _contiguous_mass(x, row, last, sd, components, kernel):
    """Reuse shared CDF edges within each contiguous run of flat bins."""
    result = np.zeros_like(x)
    for center, weight in components:
        delta = x - center[row]
        left = cdf(-np.abs(delta - 0.5) / sd, kernel)
        right = np.roll(left, -1)
        right[last] = cdf(-np.abs(delta[last] + 0.5) / sd[last], kernel)
        probability = np.abs(right - left)
        # The folded CDF changes direction inside a bin spanning the center.
        crosses = np.abs(delta) < 0.5
        probability[crosses] = 1 - left[crosses] - right[crosses]
        result += weight[row] * probability
    return result


def scores(data, params, kernel):
    """Score flat, aligned train/test counts with first centers and row offsets.

    TV and probability SSE include separate lower and upper overflow bins.
    NLL is in nats per frame. The empirical Bayes posterior predictive uses
    a Dirichlet concentration of four times each row's training count.
    """
    left = np.asarray(data["left"], dtype=np.float64)
    offsets = np.asarray(data["offsets"])
    train, test = np.asarray(data["train"]), np.asarray(data["test"])
    params = np.asarray(params, dtype=np.float64)
    components = tuple(_components(params))
    n = len(params)
    if left.shape != (n,) or not np.isfinite(left).all():
        raise ValueError("Expected one finite first bin center per row")
    if (offsets.shape != (n + 1,) or offsets.dtype.kind not in "iu" or offsets[0] != 0
            or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("Expected strictly increasing row offsets starting at zero")
    if train.shape != (offsets[-1],) or test.shape != train.shape:
        raise ValueError("Counts must align with the flat bins")
    offsets = offsets.astype(np.int64, copy=False)
    n_train = np.add.reduceat(train, offsets[:-1], dtype=np.float64)
    n_test = np.add.reduceat(test, offsets[:-1], dtype=np.float64)
    for counts, total in ((train, n_train), (test, n_test)):
        if np.any(counts < 0) or not np.isfinite(total).all() or np.any(total <= 0):
            raise ValueError("Expected finite nonnegative counts and positive totals in both splits")

    sd = params[:, 1]
    lower = left - 0.5
    upper = lower + np.diff(offsets)
    low, high = np.zeros(n), np.zeros(n)
    for center, weight in components:
        low += weight * cdf((lower - center) / sd, kernel)
        high += weight * cdf((center - upper) / sd, kernel)
    tv = 0.5 * (low + high)
    sse = low**2 + high**2
    result = {
        "tv": tv, "sse": sse, "nll": np.zeros(n), "train_nll": np.zeros(n),
        "bayes_tv": 0.8 * tv, "bayes_sse": 0.8**2 * sse, "bayes_nll": np.zeros(n),
    }

    # Batch by actual bin count, even when a single row spans multiple batches.
    for start in range(0, len(train), _BATCH_BINS):
        end = min(start + _BATCH_BINS, len(train))
        first = np.searchsorted(offsets, start, side="right") - 1
        stop = np.searchsorted(offsets, end)
        rows = slice(first, stop)
        bounds = np.clip(offsets[first:stop + 1], start, end) - start
        row = np.repeat(np.arange(first, stop), np.diff(bounds))
        x = left[row] + (np.arange(start, end) - offsets[row])
        p = _contiguous_mass(x, row, bounds[1:] - 1, sd[row], components, kernel)
        fit = train[start:end] / n_train[row]
        observed = test[start:end] / n_test[row]
        for prefix, predicted in (("", p), ("bayes_", 0.8 * p + 0.2 * fit)):
            residual = predicted - observed
            loss = -np.log(np.maximum(predicted, 1e-300))
            result[prefix + "tv"][rows] += 0.5 * np.add.reduceat(np.abs(residual), bounds[:-1])
            result[prefix + "sse"][rows] += np.add.reduceat(residual**2, bounds[:-1])
            result[prefix + "nll"][rows] += np.add.reduceat(observed * loss, bounds[:-1])
            if not prefix:
                result["train_nll"][rows] += np.add.reduceat(fit * loss, bounds[:-1])
    return result
