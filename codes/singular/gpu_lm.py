"""Batched float64 bounded Levenberg–Marquardt and variable projection."""

import math
from itertools import product

import numpy as np

from .common_fit import score_fit


_SQRT_2PI = math.sqrt(2.0 * math.pi)
_MAX_START_BINS = 1_000_000


class _BoxWeights:
    def __init__(self, size, reference, torch):
        # A face fixes each mass at its lower bound, upper bound, or leaves it
        # free. Faces with the same free coordinates share one factorization.
        free = list(product((False, True), repeat=size))
        faces = list(product((-1, 0, 1), repeat=size))
        self.free = torch.tensor(free, device=reference.device)
        self.face_free = torch.tensor(
            [free.index(tuple(v == 0 for v in face)) for face in faces], device=reference.device
        )
        self.face_lower = torch.tensor(faces, device=reference.device) < 0
        self.face_upper = torch.tensor(faces, device=reference.device) > 0
        sign = torch.tensor((-1.0, 1.0), dtype=reference.dtype, device=reference.device).repeat(size // 2)
        pairs = torch.arange(size, device=reference.device) // 2
        self.shift_mask = sign[:, None] * (pairs[:, None] == pairs[::2])

    def solve(self, design, target, lower, upper, torch):
        transpose = design.transpose(-2, -1)
        gram = transpose @ design
        rhs = (transpose @ target[..., None]).squeeze(-1)
        # A relative ridge stabilizes coincident lobes, whose masses are not
        # separately determined by the residual.
        ridge = 32 * torch.finfo(design.dtype).eps * gram.diagonal(dim1=-2, dim2=-1).amax(dim=-1)
        matrix = gram + torch.diag_embed(ridge.clamp_min(1e-300)[:, None].expand_as(rhs))

        free = self.free
        masked = matrix[:, None] * (free[..., None] & free[..., None, :])
        masked = masked + torch.diag_embed((~free).to(design.dtype))
        fixed = lower[:, None] * self.face_lower + upper[:, None] * self.face_upper
        # Solve once for the target and once per fixed-mass coordinate, then
        # combine their solutions for every face without factoring again.
        linear_system = torch.cat((rhs[..., None], -matrix), dim=-1)
        solved, _ = torch.linalg.solve_ex(masked, linear_system[:, None] * free[..., None])
        face_map = solved[:, self.face_free]
        candidate = fixed + face_map[..., 0] + (face_map[..., 1:] @ fixed[..., None]).squeeze(-1)
        feasible = ((candidate >= lower[:, None] - 1e-12) &
                    (candidate <= upper[:, None] + 1e-12)).all(dim=-1)
        candidate = torch.clamp(candidate, min=lower[:, None], max=upper[:, None])
        score = ((candidate @ matrix - 2 * rhs[:, None]) * candidate).sum(dim=-1)
        index = torch.where(feasible, score, torch.inf).argmin(dim=-1)
        rows = torch.arange(len(index), device=index.device)
        masses = candidate[rows, index]
        free = (masses > lower + 1e-12) & (masses < upper - 1e-12)
        return masses, matrix, free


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
        # Differentiate the free normal equations at the optimum. Bound
        # weights stay fixed on this face of the box.
        center_rhs = (center_basis.transpose(-2, -1) @ residual).squeeze(-1)
        width_rhs = (width_basis.transpose(-2, -1) @ residual).squeeze(-1)
        residual_term = torch.cat((
            (center_rhs[:, 1:] - center_rhs[:, :1])[..., None],
            center_rhs[:, 1:, None] * box.shift_mask,
            (width_rhs[:, 1:] - width_rhs[:, :1])[..., None],
        ), dim=-1)
        rhs = design.transpose(-2, -1) @ jacobian + residual_term
        masked = matrix * (free[..., None] & free[:, None, :])
        masked = masked + torch.diag_embed((~free).to(unit.dtype))
        derivative, _ = torch.linalg.solve_ex(masked, -rhs * free[..., None])
        jacobian = jacobian + design @ derivative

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
