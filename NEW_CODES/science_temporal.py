"""Independent descriptive checks for repeatable modes and returning states."""

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


def supported_peaks(trace, bandwidth=2.0):
    trace = np.asarray(trace, dtype=float)
    trace = trace[np.isfinite(trace)]
    if len(trace) < 20:
        return np.empty(0)
    first = np.min(trace)
    bins = np.rint(trace - first).astype(int)
    counts = np.bincount(bins)
    density = gaussian_filter1d(np.pad(counts.astype(float), 1), bandwidth, mode="constant")
    peaks, properties = find_peaks(density, prominence=0)
    min_support = max(6, math.ceil(len(trace) * 0.005))
    retained = []
    for padded, prominence in zip(peaks, properties["prominences"], strict=True):
        index = padded - 1
        nearby = counts[max(0, index - 2):index + 3].sum()
        left = counts[max(0, index - 4):max(0, index)].sum()
        right = counts[max(0, index + 1):index + 5].sum()
        if prominence >= 0.10 * density[padded] and nearby >= min_support and min(left, right) >= 2:
            retained.append(first + index)
    return np.asarray(retained)


def _repeatable_peaks(first, second):
    distances = abs(first[:, None] - second[None, :])
    # Assigning a distance above the tolerance must never displace a valid match.
    penalty = (min(distances.shape) + 1) * 4
    rows, cols = linear_sum_assignment(np.where(distances <= 4.0, distances, penalty))
    matched = distances[rows, cols] <= 4.0
    return np.sort((first[rows[matched]] + second[cols[matched]]) / 2.0)


def _switching_checks(trace, centers, valid_edges):
    if len(centers) < 2:
        return {"persistent_return": False, "episodes": 0, "returns": 0, "agreement_excess": None,
                "agreement_excess_as_fraction_of_possible": None, "agreement_threshold_reachable": None}
    boundary = (centers[:-1] + centers[1:]) / 2
    state = np.searchsorted(boundary, trace)
    gap = np.min(np.diff(centers))
    confident = np.isfinite(trace) & (abs(trace - centers[state]) <= max(1.0, gap * 0.35))
    state = np.where(confident, state, -1)
    confident_edges = valid_edges & confident[:-1] & confident[1:]
    n_adjacent = int(confident_edges.sum())
    same = np.count_nonzero(confident_edges & (state[:-1] == state[1:]))
    occupancy = np.bincount(state[confident], minlength=len(centers)).astype(float)
    n = occupancy.sum()
    excess = None
    available_excess = None
    if n > 1 and n_adjacent:
        chance = np.dot(occupancy, occupancy - 1) / (n * (n - 1))
        available_excess = float(1 - chance)
        excess = float(same / n_adjacent - chance)

    changes = np.flatnonzero((state[1:] != state[:-1]) | ~valid_edges) + 1
    bounds = np.r_[0, changes, len(trace)]
    starts, stops = bounds[:-1], bounds[1:]
    long = (state[starts] >= 0) & (stops - starts >= 2)
    starts, stops = starts[long], stops[long]
    breaks = np.r_[0, np.cumsum(~valid_edges)]
    new = starts[1:]
    old = stops[:-1] - 1
    close = (new - old <= 5) & (breaks[new] == breaks[old])
    transitions = set(zip(state[old[close]], state[new[close]], strict=True))
    returns = sum(a < b and (b, a) in transitions for a, b in transitions)
    return {
        "persistent_return": bool(returns and excess is not None and excess >= 0.10),
        "episodes": int(long.sum()),
        "returns": int(returns),
        "agreement_excess": excess,
        "agreement_excess_as_fraction_of_possible": excess / available_excess if available_excess else None,
        "agreement_threshold_reachable": available_excess >= 0.10 if available_excess is not None else None,
        "confident_adjacent_pairs": n_adjacent,
    }


def temporal_evidence(trace, valid_edges=None):
    """Use independently detected modes in two halves, and time only when supplied."""
    middle = len(trace) // 2
    first, second = supported_peaks(trace[:middle]), supported_peaks(trace[middle:])
    repeatable = _repeatable_peaks(first, second)
    result = {
        "first_half_peaks_adu": first.tolist(),
        "second_half_peaks_adu": second.tolist(),
        "repeatable_peaks_adu": repeatable.tolist(),
    }
    if valid_edges is not None:
        valid_edges = np.asarray(valid_edges, dtype=bool)
        if valid_edges.shape != (len(trace) - 1,):
            raise ValueError("Chronology edge mask must cover every adjacent frame pair")
        result.update(_switching_checks(trace, repeatable, valid_edges))
    return result
