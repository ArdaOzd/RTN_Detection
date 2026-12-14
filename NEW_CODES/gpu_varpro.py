"""Bounded variable projection for side masses, using the shared LM step."""

from dataclasses import dataclass
from itertools import product

from .common_fit import score_fit
from .fitting import LeastSquares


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

    def jacobian(self, design, center_basis, width_basis, residual, jacobian, matrix, free, torch):
        # Differentiate the free normal equations at the optimum. Bound
        # weights stay fixed on this face of the box.
        center_rhs = (center_basis.transpose(-2, -1) @ residual).squeeze(-1)
        width_rhs = (width_basis.transpose(-2, -1) @ residual).squeeze(-1)
        residual_term = torch.cat((
            (center_rhs[:, 1:] - center_rhs[:, :1])[..., None],
            center_rhs[:, 1:, None] * self.shift_mask,
            (width_rhs[:, 1:] - width_rhs[:, :1])[..., None],
        ), dim=-1)
        rhs = design.transpose(-2, -1) @ jacobian + residual_term
        masked = matrix * (free[..., None] & free[:, None, :])
        masked = masked + torch.diag_embed((~free).to(jacobian.dtype))
        derivative, _ = torch.linalg.solve_ex(masked, -rhs * free[..., None])
        jacobian = jacobian + design @ derivative
        return jacobian


def fit_case(case, *, device="cuda", max_nfev=400, score=score_fit):
    from .gpu_lm import fit_case as lm_fit
    return lm_fit(case, device=device, max_nfev=max_nfev, variable_projection=True, score=score)


@dataclass(frozen=True, kw_only=True)
class VariableProjection(LeastSquares):
    method = "varpro"
    solve = staticmethod(fit_case)
