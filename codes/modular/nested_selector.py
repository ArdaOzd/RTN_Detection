"""Select 3G retries proposed by a stored 5G solution."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .selector_math import projected_sse


NESTED_FLAGS = {"projection_improved": 1, "unexplained_gain": 2}


@dataclass(frozen=True)
class NestedSelector:
    """Project both side-peak pairs and apply either enabled gate."""

    projection_margin: float | None = 0.01
    unexplained_fraction: float | None = 0.35

    name: ClassVar[str] = "nested"
    trial_kind: ClassVar[int] = 2
    trigger_flags: ClassVar[dict[str, int]] = NESTED_FLAGS
    families: ClassVar[tuple[int, ...]] = (3,)
    required_families: ClassVar[tuple[int, ...]] = (1, 3, 5)

    def __post_init__(self):
        fractions = tuple(self.policy_options().values())
        if not fractions:
            raise ValueError("Nested refinement needs at least one trigger")
        if any(type(value) not in (int, float) or not 0 <= value < 1 for value in fractions):
            raise ValueError("Nested trigger fractions must be in [0, 1)")

    def policy_options(self):
        return {key: value for key, value in (
            ("projection_margin", self.projection_margin), ("unexplained_fraction", self.unexplained_fraction),
        ) if value is not None}

    def payload(self, base, rows, family, anchors, anchor_kind):
        return {
            "pairs": base["g5_params"][rows],
            "objective": np.stack([base[f"g{k}_weighted_sse"][rows] for k in (1, 3, 5)]),
        }

    def scan(self, case, data):
        pairs = data["pairs"]
        starts = np.stack((pairs[:, [0, 1, 4, 5, 7]], pairs[:, [2, 3, 4, 6, 7]]), axis=1)
        starts = np.clip(starts, case.lower[:, None, :], case.upper[:, None, :])
        trigger = np.zeros(len(starts), dtype=np.uint8)
        one, three, five = data["objective"]
        costs = projected_sse(case, starts)
        if self.projection_margin is not None:
            improves = costs.min(axis=1) < three * (1 - self.projection_margin)
            trigger[improves] |= NESTED_FLAGS["projection_improved"]
        if self.unexplained_fraction is not None:
            gain = one - five
            # The 1G-to-3G parameter-count penalty uses the common histogram grid.
            penalty = 3 * np.log(case.mask.sum(axis=1))
            unexplained = (gain >= penalty) & ((three - five) >= self.unexplained_fraction * gain)
            trigger[unexplained] |= NESTED_FLAGS["unexplained_gain"]
        trigger[~case.eligible | ~np.isfinite(starts).all(axis=(1, 2))] = 0
        return starts, trigger, costs
