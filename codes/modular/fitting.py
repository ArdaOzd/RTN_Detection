"""Stage-level fitting interface. The solvers still operate on whole batches."""

from dataclasses import asdict, dataclass, fields
import os
from pathlib import Path
from typing import ClassVar

from rtn.runtime import spawn_environment

from . import compare, compare_data


@dataclass(frozen=True, kw_only=True)
class Fitter:
    """Common experiment settings. Subclasses add just their solver parameters."""

    method: ClassVar[str]
    requires_cuda: ClassVar[bool] = True
    components: int = 5
    review: str = "identifiable"
    candidate_limit: int | None = None
    fit_split: str = "all"
    pixel_split: str = "all"

    def options(self):
        values = asdict(self)
        for setting in fields(Fitter):
            del values[setting.name]
        return values

    def resources(self):
        from .solver_study import allocation

        if os.environ.get("SLURM_JOB_ID"):
            workers = allocation()
        elif self.requires_cuda:
            raise RuntimeError("The GPU fitter needs a single-task GPU allocation. Submit with --submit.")
        else:
            workers = 1  # Serial CPU is also usable for small interactive experiments.
        if self.requires_cuda:
            import torch

            if torch.cuda.device_count() != 1:
                raise RuntimeError("The requested fitter needs exactly one visible CUDA device")
        return {"device": "cuda" if self.requires_cuda else "cpu", "workers": workers,
                "batch_size": 2048 if self.requires_cuda else 32,
                "refine_batch_size": 2048 if self.requires_cuda else 256}

    def fit(self, prepared, out):
        from .solver_study import ParallelFits

        plan = self.resources()
        out = Path(out)
        with compare.output_lock(out), spawn_environment():
            return compare.fit(
                prepared, self.method, self.components, out,
                workers=plan["workers"], batch_size=plan["batch_size"],
                fit_split=self.fit_split, pixel_split=self.pixel_split, review=self.review,
                candidate_limit=self.candidate_limit, backend_options=self.options(),
                record_paths=Path(prepared) == out.parent / "prepared",
                execution=ParallelFits() if os.environ.get("SLURM_JOB_ID") else None,
            )

    def refine(self, prepared, baseline, out, selection):
        from .refine import refine

        meta = compare_data.read_json(Path(baseline) / "metadata.json")
        if (meta["backend"] != self.method or meta["backend_options"] != self.options()
                or any(meta[field.name] != getattr(self, field.name) for field in fields(Fitter))):
            raise ValueError("Refinement must use the original fitter and settings")
        plan = self.resources()
        with spawn_environment():
            return refine(Path(prepared), Path(baseline), selection, Path(out), scope="all",
                          workers=plan["workers"], batch_size=plan["refine_batch_size"],
                          record_paths=(Path(prepared) == Path(out).parent / "prepared"
                                        and Path(baseline) == Path(out).parent / "initial"))


@dataclass(frozen=True, kw_only=True)
class LeastSquares(Fitter):
    max_nfev: int = 400


@dataclass(frozen=True, kw_only=True)
class Adam(Fitter):
    max_steps: int = 1200
    patience: int = 120
    stop_rel: float = 1e-8
    learning_rate: float = 0.017
