"""Corrected CPU paper fit using SciPy's bounded trust-region least squares."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

from .fitting import LeastSquares
from .common_fit import build_case, predict_and_jacobian, score_fit


def fit_cpu(case, *, max_nfev=400):
    """Keep the best measured weighted residual across shared starts for each pixel."""
    if max_nfev < 1:
        raise ValueError("max_nfev must be positive")
    n = len(case.x)
    params = np.full_like(case.lower, np.nan)
    status = np.full(n, -2, dtype=np.int16)
    converged = np.zeros(n, dtype=bool)
    nfev = np.zeros(n, dtype=np.int32)
    total_nfev = np.zeros(n, dtype=np.int32)
    start_index = np.full(n, -1, dtype=np.int16)
    starts_attempted = np.zeros(n, dtype=np.int16)
    starts_converged = np.zeros(n, dtype=np.int16)

    for row in np.flatnonzero(case.eligible):
        mask = case.mask[row]
        x, y, weights = case.x[row, mask], case.y[row, mask], case.weights[row, mask]
        bounds = (case.lower[row], case.upper[row])
        best_score = np.inf
        status[row] = -1
        last_params = None

        def evaluate(candidate):
            nonlocal last_params, residual, jacobian
            if not np.array_equal(candidate, last_params):
                density, derivative = predict_and_jacobian(x, candidate, case.family)
                last_params = candidate.copy()
                residual = (density - y) * weights
                jacobian = derivative * weights[:, None]
            return residual, jacobian

        residual = jacobian = None
        for index, initial in enumerate(case.starts[row]):
            starts_attempted[row] += 1
            try:
                fit = least_squares(lambda candidate: evaluate(candidate)[0], initial,
                                    jac=lambda candidate: evaluate(candidate)[1],
                                    bounds=bounds, method="trf", max_nfev=max_nfev)
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                continue
            total_nfev[row] += fit.nfev
            starts_converged[row] += fit.success
            score = 2.0 * fit.cost
            if np.isfinite(score) and score < best_score and np.all(np.isfinite(fit.x)):
                best_score = score
                params[row] = fit.x
                status[row] = fit.status
                converged[row] = fit.success
                nfev[row] = fit.nfev
                start_index[row] = index

    return score_fit(case, params, status=status, converged=converged, nfev=nfev, start_index=start_index,
                     total_nfev=total_nfev, starts_attempted=starts_attempted, starts_converged=starts_converged)


def fit_batch(counts, x, mask, medians, sensor, family, *, max_nfev=400):
    """Fit one candidate family to a batch of padded, unit-width histograms."""
    return fit_cpu(build_case(counts, x, mask, medians, sensor, family), max_nfev=max_nfev)


@dataclass(frozen=True, kw_only=True)
class CPUTrustRegion(LeastSquares):
    method = "cpu"
    solve = staticmethod(fit_cpu)
    requires_cuda = False
