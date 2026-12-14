"""Batched float64 bounded Levenberg–Marquardt and variable projection."""

from dataclasses import dataclass
import math

import numpy as np

from .fitting import LeastSquares
from .common_fit import score_fit
from .gpu_varpro import _BoxWeights


_SQRT_2PI = math.sqrt(2.0 * math.pi)
_MAX_START_BINS = 1_000_000


def _evaluate(unit, x, y, weights, lower, scale, n_side, box, torch):
    physical = lower + scale * unit
    nonlinear = physical if box is not None else physical[:, n_side:]
    center = nonlinear[:, :1]
    sigma = nonlinear[:, -1:, None]
    shifts = nonlinear[:, 1:-1]
    sides = torch.stack((-shifts, shifts), dim=-1).flatten(start_dim=-2)
    offsets = torch.cat((torch.zeros_like(center), sides), dim=-1)
    z = ((x - center)[..., None] - offsets[:, None]) / sigma
    profiles = torch.exp(-0.5 * z.square()) * (weights[..., None] / (_SQRT_2PI * sigma))
    weighted_y = y * weights
    design = profiles[..., 1:] - profiles[..., :1]

    if box is None:
        mass = physical[:, :n_side]
        params = physical
    else:
        mass, matrix, free = box.solve(design, weighted_y - profiles[..., 0], box.lower, box.upper, torch)
        params = torch.cat((mass, physical), dim=-1)

    lobes = torch.cat((1.0 - mass.sum(dim=-1, keepdim=True), mass), dim=-1)
    residual = ((profiles @ lobes[..., None]).squeeze(-1) - weighted_y)[..., None]
    center_basis = profiles * z / sigma
    width_basis = profiles * (z.square() - 1.0) / sigma
    weighted_center = center_basis * lobes[:, None]
    center_column = weighted_center.sum(dim=-1, keepdim=True)
    shift_columns = weighted_center[..., 2::2] - weighted_center[..., 1::2]
    width_column = width_basis @ lobes[..., None]
    jacobian = torch.cat((center_column, shift_columns, width_column), dim=-1)

    if box is None:
        jacobian = torch.cat((design, jacobian), dim=-1)
    else:
        jacobian = box.jacobian(design, center_basis, width_basis, residual, jacobian, matrix, free, torch)

    jacobian = jacobian * scale[:, None]
    transpose = jacobian.transpose(-2, -1)
    return (
        params,
        0.5 * residual.square().sum(dim=(-2, -1)),
        transpose @ jacobian,
        (transpose @ residual).squeeze(-1),
    )


def _free_coordinates(unit, gradient):
    return ~(((unit <= 1e-13) & (gradient > 0)) | ((unit >= 1 - 1e-13) & (gradient < 0)))


def _stationary(unit, gradient, cost, torch):
    projected = torch.where(_free_coordinates(unit, gradient), gradient, 0)
    return projected.abs().amax(dim=-1) <= 1e-8 * cost.sqrt().clamp_min(1.0)


def _fit_starts(starts, lower, upper, x, y, weights, n_side, project, max_nfev, torch):
    n_row, n_start, n_param = starts.shape
    inputs = tuple(value.repeat_interleave(n_start, dim=0) for value in (x, y, weights))
    box = _BoxWeights(n_side, starts, torch) if project and n_side else None
    offset = n_side if box is not None else 0
    lo = lower[:, offset:].repeat_interleave(n_start, dim=0)
    scale = upper[:, offset:].repeat_interleave(n_start, dim=0) - lo
    unit = ((starts[:, :, offset:].reshape_as(lo) - lo) / scale).clamp(0, 1)
    if box is not None:
        box.lower = lower[:, :n_side].repeat_interleave(n_start, dim=0)
        box.upper = upper[:, :n_side].repeat_interleave(n_start, dim=0)

    args = (*inputs, lo, scale)
    params, cost, hessian, gradient = _evaluate(unit, *args, n_side, box, torch)
    rows = torch.arange(len(unit), device=unit.device)
    damping = torch.full_like(cost, 1e-3)
    growth = torch.full_like(cost, 2.0)
    status = torch.where(torch.isfinite(cost), 0, -1)
    status = torch.where((status == 0) & _stationary(unit, gradient, cost, torch), 1, status)
    active = status == 0
    nfev = torch.ones_like(status)
    final_params, final_cost = params.clone(), cost.clone()
    final_status, final_nfev = status.clone(), nfev.clone()

    for iteration in range(1, max_nfev):
        # Periodic compaction limits synchronization and removes finished starts
        # from expensive histogram and linear algebra operations.
        if iteration % 8 == 1:
            final_params[rows], final_cost[rows] = params, cost
            final_status[rows], final_nfev[rows] = status, nfev
            keep = active.nonzero().flatten()
            if not len(keep):
                break
            if len(keep) < len(rows):
                rows, unit, params, cost, hessian, gradient, damping, growth, status, active, nfev = (
                    value[keep] for value in (
                        rows, unit, params, cost, hessian, gradient, damping, growth, status, active, nfev
                    )
                )
                args = tuple(value[keep] for value in args)
                if box is not None:
                    box.lower, box.upper = box.lower[keep], box.upper[keep]

        free = _free_coordinates(unit, gradient)
        diagonal = hessian.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
        system = hessian * (free[..., None] & free[:, None, :])
        system = system + torch.diag_embed(torch.where(free, damping[:, None] * diagonal, 1.0))
        direction, _ = torch.linalg.solve_ex(system, -gradient * free)
        trial_unit = (unit + direction).clamp(0, 1)
        step = trial_unit - unit
        trial_params, trial_cost, trial_hessian, trial_gradient = _evaluate(
            trial_unit, *args, n_side, box, torch
        )
        actual = cost - trial_cost
        predicted = -(step * (gradient + 0.5 * (hessian @ step[..., None]).squeeze(-1))).sum(dim=-1)
        rho = actual / predicted.clamp_min(torch.finfo(cost.dtype).tiny)
        accept = active & torch.isfinite(trial_cost) & (predicted > 0) & (actual > 0) & (rho > 1e-4)
        nfev = nfev + active

        damping = torch.where(accept, damping * (1 - (2 * rho.clamp(max=1) - 1).pow(3)).clamp_min(1 / 3),
                              damping * growth).clamp(1e-12, 1e20)
        growth = torch.where(accept, 2.0, (growth * 2).clamp_max(1e5))
        unit = torch.where(accept[:, None], trial_unit, unit)
        params = torch.where(accept[:, None], trial_params, params)
        cost = torch.where(accept, trial_cost, cost)
        hessian = torch.where(accept[:, None, None], trial_hessian, hessian)
        gradient = torch.where(accept[:, None], trial_gradient, gradient)
        ftol = accept & (rho > 0.25) & (actual <= 1e-10 * cost.clamp_min(1.0))
        status = torch.where(ftol, 2, status)
        status = torch.where(active & _stationary(unit, gradient, cost, torch), 1, status)
        active = (status == 0) & (damping < 1e20)

    final_params[rows], final_cost[rows] = params, cost
    final_status[rows], final_nfev[rows] = status, nfev
    final_cost = torch.where(torch.isfinite(final_cost), final_cost, torch.inf).reshape(n_row, n_start)
    winner = final_cost.argmin(dim=-1)
    row_index = torch.arange(n_row, device=unit.device)
    available = torch.isfinite(final_cost[row_index, winner])
    selected = row_index * n_start + winner
    return (
        final_params.reshape(n_row * n_start, n_param)[selected],
        final_status[selected],
        final_nfev[selected],
        torch.where(available, winner, -1),
        final_nfev.reshape(n_row, n_start).sum(dim=-1),
        (final_status.reshape(n_row, n_start) > 0).sum(dim=-1),
    )


def fit_case(case, *, device="cuda", max_nfev=400, variable_projection=False, score=score_fit):
    """Keep the best bounded fit per histogram across all supplied starts."""
    import torch

    if max_nfev < 1:
        raise ValueError("max_nfev must be positive")
    device = torch.device(device)
    n_row, n_start, _ = case.starts.shape
    params = np.full_like(case.lower, np.nan)
    status = np.full(n_row, -2, dtype=np.int16)
    nfev = np.zeros(n_row, dtype=np.int32)
    start_index = np.full(n_row, -1, dtype=np.int16)
    total_nfev = np.zeros(n_row, dtype=np.int32)
    starts_converged = np.zeros(n_row, dtype=np.int16)
    rows = np.flatnonzero(case.eligible)
    batch_size = max(1, _MAX_START_BINS // max(1, n_start * case.x.shape[1]))
    fields = case.starts, case.lower, case.upper, case.x, case.y, case.weights
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            tensors = (torch.as_tensor(field[batch], device=device, dtype=torch.float64) for field in fields)
            fitted = _fit_starts(*tensors, case.family - 1, variable_projection, max_nfev, torch)
            for destination, result in zip(
                (params, status, nfev, start_index, total_nfev, starts_converged), fitted
            ):
                destination[batch] = result.cpu().numpy()

    return score(
        case, params, status=status, converged=status > 0, nfev=nfev, start_index=start_index,
        total_nfev=total_nfev, starts_attempted=np.where(case.eligible, n_start, 0),
        starts_converged=starts_converged,
    )


@dataclass(frozen=True, kw_only=True)
class LevenbergMarquardt(LeastSquares):
    method = "lm"
    solve = staticmethod(fit_case)
