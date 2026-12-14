"""Numerical helpers shared by the refinement selectors."""

from .common_fit import predict


def projected_sse(case, starts):
    """Score proposed starts with the same weighted target as the solver."""
    residual = (predict(case.x[:, None], starts, case.family) - case.y[:, None]) * case.weights[:, None]
    return (residual**2).sum(axis=-1)
