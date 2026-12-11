"""Shared paper-family histogram target and diagnostics for every backend."""

from dataclasses import dataclass

import numpy as np


PARAMETER_NAMES = {
    1: ("center", "sigma"),
    3: ("left_weight", "right_weight", "center", "shift", "sigma"),
    5: ("inner_left_weight", "inner_right_weight", "outer_left_weight", "outer_right_weight",
        "center", "inner_shift", "outer_shift", "sigma"),
}
SHIFT_STARTS = {"c4": (30, 25, 20, 15, 8), "c5": (70, 42, 25, 15, 12, 8)}
# Fixed feasible pairs cover the same range in either backend and avoid trace-length-dependent starts.
PAIR_STARTS = {
    "c4": ((25, 49), (20, 40), (15, 30), (12, 24), (8, 16)),
    "c5": ((70, 99), (42, 84), (25, 50), (15, 30), (12, 24), (8, 16)),
}
PAIR_PERMUTATION = [2, 3, 0, 1, 4, 6, 5, 7]
SQRT_2PI = np.sqrt(2.0 * np.pi)


@dataclass(frozen=True)
class FitCase:
    family: int
    x: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    mask: np.ndarray
    starts: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    eligible: np.ndarray


def _histogram_target(counts, x, mask):
    counts = np.asarray(counts, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if counts.ndim != 2 or counts.shape != x.shape or counts.shape != mask.shape:
        raise ValueError("counts, bin centers and mask must have the same batch-by-bin shape")
    if not np.all(np.isfinite(counts[mask])) or np.any(counts[mask] < 0):
        raise ValueError("Included histogram counts must be finite and nonnegative")
    if not np.all(np.isfinite(x[mask])):
        raise ValueError("Included bin centers must be finite")
    counts = np.where(mask, counts, 0.0)
    x = np.where(mask, x, 0.0)
    totals = counts.sum(axis=1)
    denominator = np.maximum(totals[:, None], 1.0)
    y = counts / denominator
    weights = np.where(mask, totals[:, None] / np.sqrt(counts + 1.0), 0.0)
    return x, y, weights, mask, totals


def build_case(counts, x, mask, medians, sensor, family):
    """Produce identical starts, constraints and inverse standard deviations for each fit."""
    if sensor not in SHIFT_STARTS or family not in PARAMETER_NAMES:
        raise ValueError("Choose sensor c4 or c5 and family 1, 3 or 5")

    x, y, weights, mask, totals = _histogram_target(counts, x, mask)
    medians = np.asarray(medians, dtype=np.float64)
    if medians.shape != totals.shape:
        raise ValueError("Supply one median per histogram")
    eligible = (totals > 0) & (mask.sum(axis=1) > len(PARAMETER_NAMES[family])) & np.isfinite(medians)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    initial_sigma, min_sigma, max_shift = (4.5, 3.0, 50.0) if sensor == "c4" else (3.0, 2.0, 100.0)
    if family == 1:
        start = [[0.0, initial_sigma]]
        lower = [-5.0, min_sigma]
        upper = [5.0, 25.0]
        center = 0
    elif family == 3:
        start = [[0.2, 0.2, 0.0, shift, initial_sigma] for shift in SHIFT_STARTS[sensor]]
        lower = [0.0, 0.0, -5.0, 8.0, min_sigma]
        upper = [0.33, 0.33, 5.0, max_shift, 25.0]
        center = 2
    else:
        start = [[0.05, 0.05, 0.1, 0.1, 0.0, inner, outer, initial_sigma]
                 for inner, outer in PAIR_STARTS[sensor]]
        lower = [0.0, 0.0, 0.0, 0.0, -5.0, 8.0, 8.0, min_sigma]
        upper = [0.2, 0.2, 0.2, 0.2, 5.0, max_shift, max_shift, 25.0]
        center = 4

    starts = np.repeat(np.array(start, dtype=np.float64)[None, :, :], len(x), axis=0)
    lower = np.repeat(np.array(lower, dtype=np.float64)[None, :], len(x), axis=0)
    upper = np.repeat(np.array(upper, dtype=np.float64)[None, :], len(x), axis=0)
    starts[:, :, center] += medians[:, None]
    lower[:, center] += medians
    upper[:, center] += medians
    return FitCase(family, x, y, weights, mask, starts, lower, upper, eligible)


def _basis(x, params, family):
    x = np.asarray(x, dtype=np.float64)
    params = np.asarray(params, dtype=np.float64)
    if family == 1:
        centers = params[..., 0, None]
        lobe_weights = np.ones_like(centers)
    else:
        n_sides = family - 1
        side_weights = params[..., :n_sides]
        lobe_weights = np.concatenate((1.0 - side_weights.sum(axis=-1, keepdims=True), side_weights), axis=-1)
        center = params[..., n_sides]
        shifts = params[..., n_sides + 1:-1]
        sides = np.stack((-shifts, shifts), axis=-1).reshape(shifts.shape[:-1] + (n_sides,))
        centers = np.concatenate((center[..., None], center[..., None] + sides), axis=-1)

    sigma = params[..., -1, None, None]
    z = (x[..., :, None] - centers[..., None, :]) / sigma
    profiles = np.exp(-0.5 * z**2) / (SQRT_2PI * sigma)
    return z, profiles, lobe_weights, sigma


def predict(x, params, family):
    """Evaluate unit-area densities on a length-bin grid or a batch of grids."""
    _, profiles, lobe_weights, _ = _basis(x, params, family)
    return np.sum(profiles * lobe_weights[..., None, :], axis=-1)


def predict_and_jacobian(x, params, family):
    """Return the density and derivatives with respect to the physical parameters."""
    z, profiles, lobe_weights, sigma = _basis(x, params, family)
    contributions = profiles * lobe_weights[..., None, :]
    derivative_center = contributions * z / sigma
    density = np.sum(contributions, axis=-1)
    center = derivative_center.sum(axis=-1, keepdims=True)
    width = np.sum(contributions * (z**2 - 1.0) / sigma, axis=-1, keepdims=True)
    if family == 1:
        return density, np.concatenate((center, width), axis=-1)
    weights = profiles[..., 1:] - profiles[..., :1]
    shifts = derivative_center[..., 2::2] - derivative_center[..., 1::2]
    return density, np.concatenate((weights, center, shifts, width), axis=-1)


def holdout_sse(counts, x, mask, params, family):
    """Evaluate a fixed fit using sample totals and uncertainties of the held-out counts."""
    x, y, weights, mask, totals = _histogram_target(counts, x, mask)
    usable = (totals > 0) & np.all(np.isfinite(params), axis=1)
    # Evaluate only valid rows so failed fits or zero-sample splits preserve missing values.
    weighted_sse = np.full(len(x), np.nan)
    unweighted_sse = weighted_sse.copy()
    residual = np.where(mask[usable], predict(x[usable], np.asarray(params)[usable], family) - y[usable], 0.0)
    weighted_sse[usable] = np.sum((residual * weights[usable])**2, axis=1)
    unweighted_sse[usable] = np.sum(residual**2, axis=1)
    return weighted_sse, unweighted_sse


def score_fit(case, params, *, status, converged, nfev, start_index, **solver_details):
    """Re-evaluate chosen parameters and estimate absolute-weight local covariance.

    Rank-deficient fits keep their densities and residual scores. Their covariance
    and uncertainties remain missing. Active bounds flag symmetric errors that
    need interpretation as unconstrained local approximations.
    """
    params = np.asarray(params, dtype=np.float64).copy()
    if params.shape != case.lower.shape:
        raise ValueError("Expected the fitted parameters to match batch bounds")
    status = np.asarray(status, dtype=np.int16).copy()
    converged = np.asarray(converged, dtype=bool).copy()
    n_bins = case.mask.sum(axis=1)
    n, p = params.shape
    tolerance = 1e-6 * (case.upper - case.lower)
    within_bounds = np.all((params >= case.lower - tolerance) & (params <= case.upper + tolerance), axis=1)
    usable = case.eligible & within_bounds & np.all(np.isfinite(params), axis=1)
    status[~within_bounds] = -1
    status[~case.eligible] = -2
    converged[~usable] = False
    # Remove sub-tolerance excursions caused by arithmetic in a transformed solver.
    params[usable] = np.clip(params[usable], case.lower[usable], case.upper[usable])
    params[~usable] = np.nan
    coincident_shifts = np.zeros(n, dtype=bool)
    if case.family == 5:
        swapped = params[:, 6] < params[:, 5]
        params[swapped] = params[swapped][:, PAIR_PERMUTATION]
        coincident_shifts = usable & ((params[:, 6] - params[:, 5]) < 1.0)
    covariance = np.full((n, p, p), np.nan)
    weighted_sse = np.full(n, np.nan)
    unweighted_sse = np.full(n, np.nan)
    rank = np.zeros(n, dtype=np.int16)
    condition = np.full(n, np.nan)
    dof = np.maximum(n_bins - p, 0)
    active_bounds = usable[:, None] & ((params - case.lower <= tolerance) | (case.upper - params <= tolerance))

    for row in np.flatnonzero(usable):
        inside = case.mask[row]
        x = case.x[row, inside]
        weights = case.weights[row, inside]
        density, jacobian = predict_and_jacobian(x, params[row], case.family)
        residual = density - case.y[row, inside]
        weighted_sse[row] = np.sum((residual * weights)**2)
        unweighted_sse[row] = np.sum(residual**2)
        try:
            _, singular_values, right = np.linalg.svd(jacobian * weights[:, None], full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        threshold = singular_values[0] * np.finfo(np.float64).eps * n_bins[row]
        rank[row] = np.count_nonzero(singular_values > threshold)
        condition[row] = np.inf
        if rank[row] == p:
            condition[row] = singular_values[0] / singular_values[-1]
            covariance[row] = (right.T / singular_values**2) @ right

    return {
        "params": params,
        "errors": np.sqrt(np.diagonal(covariance, axis1=1, axis2=2)),
        "covariance": covariance,
        "weighted_sse": weighted_sse,
        "unweighted_sse": unweighted_sse,
        "dof": dof,
        "reduced_chi2": np.divide(weighted_sse, dof, out=np.full(n, np.nan), where=dof > 0),
        "jacobian_rank": rank,
        "condition_number": condition,
        "covariance_valid": np.isfinite(covariance).all(axis=(1, 2)),
        "active_bounds": active_bounds,
        "coincident_shifts": coincident_shifts,
        "status": status,
        "converged": converged,
        "nfev": np.asarray(nfev, dtype=np.int32),
        "start_index": np.asarray(start_index, dtype=np.int16),
        **solver_details,
    }
