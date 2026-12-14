"""Bounded implicit Adam with periodic removal of finished starts."""

from dataclasses import dataclass
import math

import numpy as np

from .fitting import Adam
from .common_fit import score_fit
from .gpu_fit import (
    DEFAULT_DTYPE,
    DEFAULT_MAX_STEPS,
    DEFAULT_PATIENCE,
    DEFAULT_STOP_REL,
    LEARNING_RATES,
    _predict,
)


def _compact_optimizer(unit, survivors, optimizer):
    """Keep the survivors' moments and the optimizer's absolute step."""
    compact_unit = unit.detach().index_select(0, survivors).requires_grad_()
    state = optimizer.state.pop(unit)
    state["exp_avg"] = state["exp_avg"].index_select(0, survivors)
    state["exp_avg_sq"] = state["exp_avg_sq"].index_select(0, survivors)
    optimizer.param_groups[0]["params"] = [compact_unit]
    optimizer.state[compact_unit] = state
    return compact_unit


def _fit_starts(case, rows, dtype, device, max_steps, patience, stop_rel,
                max_starts, learning_rate, compact_every, torch):
    def tensor(values):
        return torch.as_tensor(values, dtype=dtype, device=device)

    starts = tensor(case.starts[rows, :max_starts])
    _, start_count, p = starts.shape
    n_side = case.family - 1
    lower = tensor(case.lower[rows]).repeat_interleave(start_count, dim=0)
    upper = tensor(case.upper[rows]).repeat_interleave(start_count, dim=0)
    span = upper - lower
    unit = ((starts.flatten(0, 1) - lower) / span).clamp_(0, 1).requires_grad_()
    optimizer = torch.optim.Adam([unit], lr=learning_rate, fused=device.type == "cuda")
    histograms = tensor(np.stack((case.x[rows], case.y[rows], case.weights[rows]), axis=1))
    histograms = histograms.repeat_interleave(start_count, dim=0)
    x, y, weights = histograms.unbind(dim=1)
    index = (torch.as_tensor(rows, device=device)[:, None] * start_count
             + torch.arange(start_count, device=device)).flatten()

    result_size = len(case.eligible) * start_count
    result_loss = torch.full((result_size,), torch.inf, dtype=dtype, device=device)
    result_params = torch.full((result_size, p), torch.nan, dtype=dtype, device=device)
    result_status = torch.full((result_size,), -2, dtype=torch.int16, device=device)
    result_nfev = torch.zeros(result_size, dtype=torch.int32, device=device)
    result_predictions = torch.zeros_like(result_nfev)

    active = torch.ones(len(index), dtype=torch.bool, device=device)
    best_loss = torch.full((len(index),), torch.inf, dtype=dtype, device=device)
    reference_loss = best_loss.clone()
    best_params = torch.full_like(unit, torch.nan)
    wait = torch.zeros(len(index), dtype=torch.int32, device=device)
    nfev = torch.zeros_like(wait)
    status = torch.zeros(len(index), dtype=torch.int16, device=device)
    evaluations = 0

    def save_results():
        result_loss[index] = best_loss
        result_params[index] = best_params
        result_status[index] = status
        result_nfev[index] = nfev
        result_predictions[index] = evaluations

    for step in range(max_steps + 1):
        if step and step % compact_every == 0:
            survivors = active.nonzero(as_tuple=True)[0]
            if len(survivors) == 0:
                break
            if len(survivors) < len(index):
                save_results()
                unit = _compact_optimizer(unit, survivors, optimizer)
                index = index.index_select(0, survivors)
                lower = lower.index_select(0, survivors)
                span = span.index_select(0, survivors)
                histograms = histograms.index_select(0, survivors)
                x, y, weights = histograms.unbind(dim=1)
                best_loss = best_loss.index_select(0, survivors)
                reference_loss = reference_loss.index_select(0, survivors)
                best_params = best_params.index_select(0, survivors)
                wait = wait.index_select(0, survivors)
                nfev = nfev.index_select(0, survivors)
                status = status.index_select(0, survivors)
                active = torch.ones_like(status, dtype=torch.bool)

        optimizer.zero_grad(set_to_none=True)
        prediction, params = _predict(lower + span * unit, x, n_side, False, torch)
        loss = ((prediction - y) * weights).square().sum(dim=-1)
        evaluations = step + 1
        with torch.no_grad():
            finite = torch.isfinite(loss)
            improved = active & finite & (loss < best_loss)
            best_loss = torch.where(improved, loss, best_loss)
            best_params = torch.where(improved[:, None], params, best_params)
            nfev += active

            threshold = stop_rel * reference_loss.clamp_min(1)
            meaningful = torch.isinf(reference_loss) | (reference_loss - loss > threshold)
            meaningful &= active & finite
            wait = torch.where(meaningful, 0, wait + active)
            reference_loss = torch.where(meaningful, loss, reference_loss)
            stopped = active & finite & (wait >= patience)
            status.masked_fill_(stopped, 1)
            status.masked_fill_(active & ~finite, -1)
            active &= finite & ~stopped

        if step == max_steps:
            break
        # A stopped start's saved result is final. Its unit parameters and moments
        # may change until compaction because each start's Adam update is independent.
        torch.where(active, loss, 0).sum().backward()
        optimizer.step()
        with torch.no_grad():
            unit.clamp_(0, 1)

    save_results()
    result_loss = result_loss.view(-1, start_count)
    result_status = result_status.view_as(result_loss)
    result_nfev = result_nfev.view_as(result_loss)
    row = torch.arange(len(case.eligible), device=device)
    winner = result_loss.argmin(dim=1)
    available = torch.isfinite(result_loss[row, winner])
    return (
        result_params.view(-1, start_count, p)[row, winner].cpu().numpy(),
        result_status[row, winner].cpu().numpy(),
        result_nfev[row, winner].cpu().numpy(),
        torch.where(available, winner, -1).cpu().numpy(),
        result_nfev.sum(dim=1).cpu().numpy(),
        (result_nfev > 0).sum(dim=1).cpu().numpy(),
        (result_status > 0).sum(dim=1).cpu().numpy(),
        result_predictions.view_as(result_loss).sum(dim=1).cpu().numpy(),
        np.full(len(case.eligible), start_count * evaluations, dtype=np.int64),
    )


def fit_case(case, *, device="cuda", max_steps=DEFAULT_MAX_STEPS, patience=DEFAULT_PATIENCE,
             stop_rel=DEFAULT_STOP_REL, max_starts=None, learning_rate=LEARNING_RATES["gpu_codes"],
             dtype=DEFAULT_DTYPE, compact_every=16, score=score_fit):
    """Fit the shared case and count candidate predictions, including pending stops.

    The dense count assumes every start stays in the tensor for the same number
    of loop iterations. The actual count excludes ineligible and compacted starts.
    """
    import torch

    if dtype not in {"float32", "float64"}:
        raise ValueError(f"Unknown fit precision {dtype!r}")
    if max_steps < 1 or patience < 1 or compact_every < 1 or not 0 < stop_rel < 1:
        raise ValueError("Require positive max_steps, patience and compact_every and 0 < stop_rel < 1")
    if max_starts is not None and max_starts < 1:
        raise ValueError("Require a positive max_starts")
    if learning_rate is None:
        learning_rate = LEARNING_RATES["gpu_codes"]
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Require a positive finite learning rate")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The GPU fitter requires an available CUDA device")

    rows = np.flatnonzero(case.eligible)
    if rows.size:
        params, status, nfev, start_index, total, attempted, converged, predictions, dense = _fit_starts(
            case, rows, getattr(torch, dtype), device, max_steps, patience,
            stop_rel, max_starts, learning_rate, compact_every, torch
        )
    else:
        size = len(case.eligible)
        params = np.full_like(case.lower, np.nan)
        status = np.full(size, -2, dtype=int)
        start_index = np.full(size, -1, dtype=int)
        nfev = total = attempted = converged = predictions = dense = np.zeros(size, dtype=int)
    return score(
        case, params, status=status, converged=status > 0, nfev=nfev, start_index=start_index,
        total_nfev=total, starts_attempted=attempted, starts_converged=converged,
        prediction_evaluations=predictions, dense_prediction_evaluations=dense,
    )


@dataclass(frozen=True, kw_only=True)
class AdaptiveAdam(Adam):
    method = "adam"
    solve = staticmethod(fit_case)
    dtype: str = DEFAULT_DTYPE
    compact_every: int = 16
