"""Repaired CUDA fitters descended from Phoebe's gpu_codes notebooks.

Both use bounded Adam on the shared weighted histogram objective. gpu_codes
derives the center mass from bounded side masses. gpu_codes_w0 optimizes center
mass directly and allocates its complement using normalized raw side ratios.
"""

import math

import numpy as np

from .common_fit import build_case, score_fit


LEARNING_RATES = {"gpu_codes": 0.017, "gpu_codes_w0": 0.015}
DEFAULT_MAX_STEPS = 1200
DEFAULT_PATIENCE = 120
DEFAULT_STOP_REL = 1e-8
DEFAULT_DTYPE = "float32"


def _side_ratios(raw, torch):
    total = raw.sum(dim=-1, keepdim=True)
    safe_total = torch.where(total > 0, total, 1)
    return torch.where(total > 0, raw / safe_total, 1 / raw.shape[-1])


def _implicit_masses(side, torch):
    return torch.cat((1 - side.sum(dim=-1, keepdim=True), side), dim=-1)


def _explicit_masses(native, n_side, torch):
    center = native[..., -1:]
    side = _side_ratios(native[..., :n_side], torch) * (1 - center)
    return torch.cat((center, side), dim=-1)


def _native_problem(starts, lower, upper, n_side, explicit, torch):
    if not explicit:
        return starts, lower, upper

    center = 1 - starts[..., :n_side].sum(dim=-1, keepdim=True)
    ratios = _side_ratios(starts[..., :n_side], torch)
    native_starts = torch.cat((ratios, starts[..., n_side:], center), dim=-1)
    side_min = lower[..., :n_side].sum(dim=-1, keepdim=True)
    side_max = upper[..., :n_side].sum(dim=-1, keepdim=True)
    native_lower = torch.cat(
        (torch.zeros_like(lower[..., :n_side]), lower[..., n_side:], 1 - side_max), dim=-1
    )
    native_upper = torch.cat(
        (torch.ones_like(upper[..., :n_side]), upper[..., n_side:], 1 - side_min), dim=-1
    )
    return native_starts, native_lower, native_upper


def _project_explicit(unit, native_lower, native_span, mass_lower, mass_upper, n_side, torch):
    native = native_lower + native_span * unit
    raw_ratios = _side_ratios(native[..., :n_side], torch)
    masses = (raw_ratios * (1 - native[..., -1:])).clamp(min=mass_lower, max=mass_upper)
    total = masses.sum(dim=-1, keepdim=True)
    denominator = torch.where(total > 0, total, 1)
    # Fix the scale of the raw ratios, keeping their direction at zero mass.
    unit[..., :n_side] = torch.where(total > 0, masses / denominator, raw_ratios)
    unit[..., -1:] = (1 - total - native_lower[..., -1:]) / native_span[..., -1:]
    unit.clamp_(0, 1)


def _predict(native, x, n_side, explicit, torch):
    center = native[..., n_side]
    sigma = native[..., n_side + n_side // 2 + 1]
    shifts = native[..., n_side + 1:n_side + 1 + n_side // 2]
    signs = torch.stack((-shifts, shifts), dim=-1).flatten(start_dim=-2)
    offsets = torch.cat((torch.zeros_like(center[..., None]), signs), dim=-1)
    z = ((x - center[..., None])[..., None] - offsets[..., None, :]) / sigma[..., None, None]
    kernels = torch.exp(-0.5 * z.square())
    if explicit:
        masses = _explicit_masses(native, n_side, torch)
        canonical = torch.cat((masses[..., 1:], native[..., n_side:-1]), dim=-1)
    else:
        masses = _implicit_masses(native[..., :n_side], torch)
        canonical = native
    prediction = (kernels * masses[..., None, :]).sum(dim=-1)
    return prediction / (math.sqrt(2 * math.pi) * sigma[..., None]), canonical


def _device_result(case, variant, dtype, device, max_steps, patience, stop_rel,
                   max_starts, learning_rate, torch):
    def tensor(values):
        return torch.as_tensor(values, dtype=dtype, device=device)

    p = case.starts.shape[-1]
    n_side = {2: 0, 5: 2, 8: 4}[p]
    explicit = variant == "gpu_codes_w0" and n_side > 0
    starts = tensor(case.starts[:, :max_starts])
    lower = tensor(case.lower)[:, None, :]
    upper = tensor(case.upper)[:, None, :]
    start, native_lower, native_upper = _native_problem(starts, lower, upper, n_side, explicit, torch)
    span = native_upper - native_lower
    unit = ((start - native_lower) / span).clamp_(0, 1).requires_grad_()
    optimizer = torch.optim.Adam([unit], lr=learning_rate, fused=device.type == "cuda")

    x = tensor(case.x)[:, None, :]
    y = tensor(case.y)[:, None, :]
    weights = tensor(case.weights)[:, None, :]
    eligible = torch.as_tensor(case.eligible, device=device)
    active = eligible[:, None].expand(unit.shape[:2]).clone()
    best_loss = torch.full(unit.shape[:2], torch.inf, dtype=dtype, device=device)
    reference_loss = best_loss.clone()
    best_params = torch.full_like(starts, torch.nan)
    wait = torch.zeros(unit.shape[:2], dtype=torch.int32, device=device)
    nfev = torch.zeros_like(wait)
    status = torch.where(active, 0, -2)

    # Stage all starts together. The summed objective gives each start and row
    # independent Adam moments because their parameters are disjoint.
    for step in range(max_steps + 1):
        if step % 16 == 0 and not bool(active.any()):
            break
        optimizer.zero_grad(set_to_none=True)
        prediction, params = _predict(native_lower + span * unit, x, n_side, explicit, torch)
        loss = ((prediction - y) * weights).square().sum(dim=-1)
        with torch.no_grad():
            finite = torch.isfinite(loss)
            improved = active & finite & (loss < best_loss)
            best_loss = torch.where(improved, loss, best_loss)
            best_params = torch.where(improved[..., None], params, best_params)
            nfev += active

            threshold = stop_rel * reference_loss.clamp_min(1)
            meaningful = torch.isinf(reference_loss) | (reference_loss - loss > threshold)
            meaningful &= active & finite
            wait = torch.where(meaningful, 0, wait + active)
            reference_loss = torch.where(meaningful, loss, reference_loss)
            stopped = active & finite & (wait >= patience)
            status = torch.where(stopped, 1, status)
            status = torch.where(active & ~finite, -1, status)
            active &= finite & ~stopped

        if step == max_steps:
            break
        torch.where(active, loss, 0).sum().backward()
        previous = unit.detach().clone()
        optimizer.step()
        with torch.no_grad():
            unit.clamp_(0, 1)
            if explicit:
                _project_explicit(unit, native_lower, span, lower[..., :n_side],
                                  upper[..., :n_side], n_side, torch)
            unit.copy_(torch.where(active[..., None], unit, previous))

    row = torch.arange(len(starts), device=device)
    winner = best_loss.argmin(dim=1)
    available = torch.isfinite(best_loss[row, winner])
    chosen_status = status[row, winner]
    return (
        best_params[row, winner].cpu().numpy(),
        chosen_status.cpu().numpy(),
        nfev[row, winner].cpu().numpy(),
        torch.where(available, winner, -1).cpu().numpy(),
        nfev.sum(dim=1).cpu().numpy(),
        (nfev > 0).sum(dim=1).cpu().numpy(),
        (status > 0).sum(dim=1).cpu().numpy(),
    )


def fit_batch(counts, x, mask, medians, sensor, family, *, variant="gpu_codes",
              device="cuda", max_steps=DEFAULT_MAX_STEPS, patience=DEFAULT_PATIENCE,
              stop_rel=DEFAULT_STOP_REL, max_starts=None, learning_rate=None, dtype=DEFAULT_DTYPE):
    """Fit one Gaussian family to a padded batch of per-pixel histograms.

    An optimizer status of 1 records patience-based termination, 0 an exhausted
    step budget, -1 a numerical failure and -2 an ineligible histogram.
    """
    import torch

    if variant not in LEARNING_RATES:
        raise ValueError(f"Unknown GPU fitter {variant!r}")
    if dtype not in {"float32", "float64"}:
        raise ValueError(f"Unknown fit precision {dtype!r}")
    if max_steps < 1 or patience < 1 or not 0 < stop_rel < 1:
        raise ValueError("Require positive max_steps and patience and 0 < stop_rel < 1")
    if max_starts is not None and max_starts < 1:
        raise ValueError("Require a positive max_starts")
    if learning_rate is None:
        learning_rate = LEARNING_RATES[variant]
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Require a positive finite learning rate")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The GPU fitter requires an available CUDA device")

    case = build_case(counts, x, mask, medians, sensor, family)
    p = case.starts.shape[-1]
    if np.any(case.eligible):
        params, status, nfev, start_index, total, attempted, converged = _device_result(
            case, variant, getattr(torch, dtype), device, max_steps, patience,
            stop_rel, max_starts, learning_rate, torch
        )
    else:
        size = len(case.eligible)
        params = np.full((size, p), np.nan)
        status = np.full(size, -2, dtype=int)
        start_index = np.full(size, -1, dtype=int)
        nfev = total = attempted = converged = np.zeros(size, dtype=int)
    return score_fit(
        case, params, status=status, converged=status > 0, nfev=nfev, start_index=start_index,
        total_nfev=total, starts_attempted=attempted, starts_converged=converged
    )
