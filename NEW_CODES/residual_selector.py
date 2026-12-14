"""Select residual-guided retries seeded from a lower-order fit."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .seed_dev import _seeds
from .selector_math import projected_sse


RESIDUAL_FLAGS = {"projection_improved": 1, "incumbent_missing": 2}


@dataclass(frozen=True)
class ResidualSelector:
    """Use residual peaks when they beat the incumbent or it is missing."""

    projection_margin: float | None = 0.01
    families: tuple[int, ...] = (3, 5)

    name: ClassVar[str] = "residual"
    trial_kind: ClassVar[int] = 1
    trigger_flags: ClassVar[dict[str, int]] = RESIDUAL_FLAGS
    required_families: ClassVar[tuple[int, ...]] = (1, 3)

    def __post_init__(self):
        object.__setattr__(self, "families", tuple(self.families))
        margin = self.projection_margin
        if margin is not None and (type(margin) not in (int, float) or not 0 <= margin < 1):
            raise ValueError("The residual projection margin must be in [0, 1)")

    def policy_options(self):
        # A legacy residual setting of true retries every finite proposal.
        return True if self.projection_margin is None else {"projection_margin": self.projection_margin}

    def payload(self, base, rows, family, anchors, anchor_kind):
        return {
            "anchors": anchors[rows],
            "scan_anchor_kind": anchor_kind[rows],
            "incumbent": base[f"g{family}_weighted_sse"][rows],
        }

    def scan(self, case, data):
        anchors = data["anchors"]
        eligible = case.eligible & np.isfinite(anchors).all(axis=1)
        starts = case.starts[:, :2].copy()
        for row in np.flatnonzero(eligible):
            use = case.mask[row]
            starts[row] = _seeds(case.x[row, use], case.y[row, use], case.weights[row, use], anchors[row],
                                 case.family, case.lower[row], case.upper[row])
        costs = np.where(eligible[:, None], projected_sse(case, starts), np.nan)
        minimum = costs.min(axis=1)
        eligible &= np.isfinite(minimum)
        if self.projection_margin is None:
            return starts, eligible.astype(np.uint8), costs
        incumbent = data["incumbent"]
        finite = np.isfinite(incumbent)
        better = eligible & finite & (minimum < (1 - self.projection_margin) * incumbent)
        missing = eligible & ~finite
        trigger = (better.astype(np.uint8) * RESIDUAL_FLAGS["projection_improved"]
                   + missing * RESIDUAL_FLAGS["incumbent_missing"])
        return starts, trigger, costs
