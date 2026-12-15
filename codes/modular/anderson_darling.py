"""Dithered normal Anderson–Darling classification for prepared tiles."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from rtn.screen import SIGNIFICANCE_LEVELS, screen_traces


DEFAULT_DITHER_SEED = 314159


@dataclass(frozen=True)
class DitheredAD:
    """Use a strict upper cutoff at one of the normal AD significance levels (%)."""

    name: ClassVar[str] = "anderson_darling"
    dither_seed: int | None = DEFAULT_DITHER_SEED
    significance_level: float = 1.0

    def start(self, n_frames: int, *, first_pixel: int = 0) -> "_DitheredADRun":
        """Start at a row-major pixel offset in the tile's dither stream."""
        if n_frames < 2:
            raise ValueError("Anderson–Darling screening requires at least two samples")
        if first_pixel < 0:
            raise ValueError("The first pixel must be nonnegative")
        levels = np.flatnonzero(SIGNIFICANCE_LEVELS == self.significance_level)
        if not len(levels):
            raise ValueError("Choose a normal AD significance level of 15, 10, 5, 2.5, or 1 percent")
        return _DitheredADRun(self, int(levels[0]), first_pixel * n_frames)


class _DitheredADRun:
    def __init__(self, config: DitheredAD, cutoff_index: int, skip: int):
        self._config = config
        self._cutoff_index = cutoff_index
        self._rng = np.random.Generator(np.random.PCG64(config.dither_seed))
        # Each float64 uniform consumes one PCG64 output, including invalid traces.
        if skip:
            self._rng.bit_generator.advance(skip)
        self._critical = None

    def classify(self, traces: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Consume draws for every pixel so invalid traces and block boundaries preserve the stream.
        statistic, self._critical = screen_traces(traces[None], rng=self._rng, block_pixels=len(traces))
        return statistic[0], statistic[0] > self._critical[self._cutoff_index]

    def metadata(self) -> dict:
        if self._critical is None:
            raise RuntimeError("Run the AD classifier before recording its critical values")
        return {
            "dither_seed": None if self._config.dither_seed is None else int(self._config.dither_seed),
            "dither_rng": "PCG64, uniform [-0.5, 0.5) in row-column-frame order, screening only",
            "significance_level_percent": float(self._config.significance_level),
            "critical_values": self._critical.tolist(),
            "threshold": float(self._critical[self._cutoff_index]),
        }
