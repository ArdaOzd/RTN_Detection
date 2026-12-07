"""Bounded normal Anderson–Darling tests on dithered pixel traces."""

import numpy as np
from scipy.special import log_ndtr


SIGNIFICANCE_LEVELS = np.array([15, 10, 5, 2.5, 1])


def screen_traces(traces, *, seed=None, block_pixels=None, rng=None):
    """Return the statistic map and the SciPy normal critical values.

    Draw PCG64 uniforms once in row-major (row, column, frame) order.
    Partitioning that stream into different block sizes preserves its values.
    """
    height, width, n_frames = traces.shape
    if height < 1 or width < 1 or n_frames < 2:
        raise ValueError('Anderson–Darling screening requires nonempty traces with at least two samples')
    if block_pixels is None:
        block_pixels = max(1, 64 * 1024**2 // (32 * n_frames))
    if block_pixels < 1:
        raise ValueError('Anderson–Darling block size must be positive')
    if rng is None:
        rng = np.random.Generator(np.random.PCG64(seed))
    elif seed is not None:
        raise ValueError('Pass either a screening seed or a shared generator')
    rank = np.arange(1, n_frames + 1)
    weights = (2 * rank - 1.0) / n_frames
    critical = np.around(np.array([0.576, 0.656, 0.787, 0.918, 1.092]) /
                         (1.0 + 4.0/n_frames - 25.0/n_frames/n_frames), 3)
    flattened = traces.reshape(-1, n_frames)
    stats = np.empty(height * width, dtype=np.float64)
    for start in range(0, len(stats), block_pixels):
        stop = min(start + block_pixels, len(stats))
        dithered = rng.uniform(-0.5, 0.5, size=(stop - start, n_frames))
        np.add(dithered, flattened[start:stop], out=dithered)
        center = dithered.mean(axis=1, keepdims=True)
        scale = dithered.std(axis=1, ddof=1, keepdims=True)
        dithered.sort(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            dithered -= center
            dithered /= scale
            tails = log_ndtr(dithered)
            tails += log_ndtr(-dithered[:, ::-1])
            tails *= weights
            stats[start:stop] = -n_frames - tails.sum(axis=1)
    return stats.reshape(height, width), critical


def candidate_coordinates(stats, cutoff, *, cap=1_000_000, seed=None):
    coords = np.argwhere(stats > cutoff)
    if cap is not None and len(coords) > cap:
        # The cap operates once on the global coordinate list, independently of dither.
        sampled = np.random.default_rng(seed).choice(len(coords), size=cap, replace=False)
        coords = coords[sampled]
    return coords
