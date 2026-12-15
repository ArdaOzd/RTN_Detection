"""Allocation-aware fitting for the frozen paper tiles and matched controls."""

import argparse
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from pathlib import Path

from rtn.runtime import configure_native_environment

if __name__ == "__main__":
    configure_native_environment()

import numpy as np
import scipy

from . import compare, compare_data
from .cluster import Config, active_scheduler, allocation
from .common_fit import PARAMETER_NAMES, build_case, holdout_sse, score_fit
from .cpu_fit import CPUTrustRegion
from .gpu_adaptive import AdaptiveAdam
from .gpu_fused_adam import FusedAdam
from .gpu_lm import LevenbergMarquardt
from .gpu_trf import GPUTrustRegion
from .gpu_varpro import VariableProjection
from .worker_pool import fit_pool


METHODS = {cls.method: cls for cls in (
    CPUTrustRegion, AdaptiveAdam, FusedAdam, GPUTrustRegion, LevenbergMarquardt, VariableProjection,
)}
SOURCES = {
    "cpu": ("cpu_fit.py",),
    "adam": ("gpu_fit.py", "gpu_adaptive.py"),
    "fused": ("gpu_fit.py", "gpu_fused_adam.py"),
    "trf": ("gpu_trf.py",),
    "lm": ("gpu_lm.py", "gpu_varpro.py"),
    "varpro": ("gpu_lm.py", "gpu_varpro.py"),
}


def batches(lengths, cap, *, adaptive):
    """Stable groups in increasing width order. Limit padding to 20% on CUDA."""
    if cap < 1 or np.any(lengths <= 0):
        raise ValueError("Positive bin counts and batch size required")
    order = np.argsort(lengths, kind="stable")
    widths = lengths[order]
    start = 0
    while start < len(order):
        stop = min(start + cap, len(order))
        if adaptive:
            stop = min(stop, int(np.searchsorted(widths, widths[start] * 6 // 5, side="right")))
        yield order[start:stop]
        start = stop


def _defer(case, params, **details):
    return params, details


def solve_gpu(method, case, options, *, score=score_fit):
    if method not in METHODS or not METHODS[method].requires_cuda:
        raise ValueError("Unknown GPU solver")
    return METHODS[method].solve(case, score=score, **options)


def _diagnostics(case, test, params, details):
    result = score_fit(case, params, **details)
    if test is None:
        weighted, unweighted = (np.full(len(params), np.nan) for _ in range(2))
    else:
        weighted, unweighted = holdout_sse(test, case.x, case.mask, result["params"], case.family)
    result["heldout_weighted_sse"] = weighted
    result["heldout_unweighted_sse"] = unweighted
    n_bins = np.maximum(1, case.mask.sum(axis=1))
    result["bic"] = result["weighted_sse"] + len(PARAMETER_NAMES[case.family]) * np.log(n_bins)
    return result


def _store(result, rows, values, n):
    for name, value in values.items():
        if name not in result:
            result[name] = np.empty((n, *value.shape[1:]), dtype=value.dtype)
        result[name][rows] = value


class ParallelFits:
    """Keep CUDA in the parent and overlap host preparation and diagnostics.

    Set RTN_GPU_LOOKAHEAD=0 or pass lookahead=False for synchronous preparation.
    """

    methods = tuple(SOURCES)

    def __init__(self, *, lookahead=None):
        self.lookahead = os.environ.get("RTN_GPU_LOOKAHEAD", "1") != "0" if lookahead is None else lookahead

    @staticmethod
    def sources(backend):
        return ("solver_study.py", "worker_pool.py", "fitting.py", "cluster.py",
                *SOURCES[backend])

    def fit_all(self, hist, chosen, medians, lengths, families, config, usage):
        method = config["backend"]
        cpu = method == "cpu"
        workers = config["workers"]
        pool_size = workers if cpu and workers > 1 else workers - 1
        groups = list(batches(lengths, config["batch_size"], adaptive=not cpu))
        if not groups:
            # Produce correctly shaped empty fit arrays without spawning workers.
            self.stats = {"pool_size": 0, "gpu_lookahead": False, "batches_per_family": 0, "families": {}}
            counts = compare.padded_histograms(hist, chosen, "counts")
            return {k: compare.fit_chunk((*counts, medians), method, config["sensor"], k, {},
                                         config["fit_split"]) for k in families}
        # Give long histograms a head start to reduce end-of-stage imbalance.
        groups.reverse()
        padded = sum(len(rows) * int(max(lengths[rows])) for rows in groups)
        lookahead = not cpu and self.lookahead and workers >= 3 and len(groups) > 1
        self.stats = {
            "scheduler": active_scheduler(),
            "worker_budget": workers,
            "pool_size": pool_size,
            "gpu_lookahead": lookahead,
            "batches_per_family": len(groups),
            "padding_fraction": padded / int(lengths.sum()) - 1,
            "numpy": np.__version__, "scipy": scipy.__version__, "families": {},
        }
        if self.stats["scheduler"] == "slurm" and os.environ.get("SLURM_CPUS_PER_TASK"):
            self.stats["slurm_cpus"] = int(os.environ["SLURM_CPUS_PER_TASK"])
        if not cpu:
            import torch
            if torch.cuda.device_count() != 1:
                raise RuntimeError("Exactly one allocated CUDA device required")
            torch.set_num_threads(1)
            torch.cuda.reset_peak_memory_stats()
            self.stats["torch"] = str(torch.__version__)
            self.stats["cuda"] = torch.version.cuda
        fitted = {}
        preparation = ThreadPoolExecutor(max_workers=1) if lookahead else nullcontext()
        try:
            with fit_pool(pool_size) as pool, preparation as preparer:
                for family in families:
                    fitted[family] = self._family(pool, groups, hist, chosen, medians, family, config, preparer)
                    usage.mark(f"fit_g{family}")
        finally:
            if pool_size:
                usage.mark("worker_accounting")
        return fitted

    def _family(self, pool, groups, hist, chosen, medians, family, config, preparer=None):
        method, options = config["backend"], config["backend_options"]
        fit_split = config["fit_split"]
        key = "train_counts" if fit_split == "train" else "counts"
        pending, result = {}, {}
        slots = self.stats["pool_size"]
        limit = slots if preparer is not None else max(1, 2 * slots)
        gpu_seconds = 0.0

        def prepare(rows):
            counts, x, mask, test = compare.padded_histograms(hist, chosen[rows], key)
            case = build_case(counts, x, mask, medians[rows], config["sensor"], family)
            return case, test if fit_split == "train" else None

        def collect():
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                _store(result, pending.pop(future), future.result(), len(chosen))

        ahead = None
        for index, rows in enumerate(groups):
            while len(pending) >= limit:
                collect()
            if method == "cpu":
                chunk = compare.padded_histograms(hist, chosen[rows], key)
                function = compare.fit_chunk
                args = ((*chunk, medians[rows]), "cpu", config["sensor"], family, options, fit_split)
            else:
                case, test = prepare(rows) if ahead is None else ahead.result()
                ahead = (preparer.submit(prepare, groups[index + 1])
                         if preparer is not None and index + 1 < len(groups) else None)
                start = time.perf_counter()
                params, details = solve_gpu(method, case, options, score=_defer)
                # Returned arrays are on the host. This includes transfers and CUDA startup.
                gpu_seconds += time.perf_counter() - start
                function = _diagnostics
                args = (case, test, params, details)
            if pool is None:
                _store(result, rows, function(*args), len(chosen))
            else:
                # The parent has its own CPU. Preparation borrows one diagnostic
                # slot until either it or an earlier diagnostic finishes.
                if ahead is not None and len(pending) == slots - 1:
                    wait((*pending, ahead), return_when=FIRST_COMPLETED)
                pending[pool.submit(function, *args)] = rows
        while pending:
            collect()
        stats = {"total_nfev": int(result["total_nfev"].sum())}
        if method != "cpu":
            stats["solver_wall_seconds"] = gpu_seconds
        if method in ("adam", "fused"):
            for key in ("prediction_evaluations", "dense_prediction_evaluations"):
                stats[key] = int(result[key].sum())
        self.stats["families"][str(family)] = stats
        print(config["sensor"], method, family, stats, flush=True)
        return result


def run(reference, out, camera, method, cohort, batch_size=None):
    Config.load().require_allocation(cuda=METHODS[method].requires_cuda, scheduled=True)
    workers = allocation()
    control = cohort == "controls"
    heldout = cohort == "heldout"
    root = {"full": "fits/r1", "heldout": "fits/holdout-r1", "controls": "controls/r1"}[cohort]
    prepared = reference / "controls/r1" / camera / "prepared" if control else reference / "prepared" / camera
    old = compare_data.read_json(reference / root / camera / "cpu/metadata.json")
    if (compare_data.digest(prepared / "metadata.json") != old["prepared_metadata_sha256"]
            or old["sensor"] != camera or old["review"] != "identifiable"):
        raise ValueError("The frozen CPU reference does not match the requested input")
    if batch_size is None:
        batch_size = 32 if method == "cpu" else 2048
    options = METHODS[method]().options()
    with compare.output_lock(out):
        return compare.fit(prepared, method, 5, out, workers=workers, batch_size=batch_size,
                           fit_split="train" if heldout else "all", pixel_split="heldout" if heldout else "all",
                           execution=ParallelFits(), backend_options=options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Override the configured frozen reference directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--camera", choices=("c4", "c5"), required=True)
    parser.add_argument("--method", choices=SOURCES, required=True)
    parser.add_argument("--cohort", choices=("full", "heldout", "controls"), required=True)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    config = Config.load()
    args.reference = args.reference or config.path("REFERENCE")
    if args.reference is None:
        parser.error("Set REFERENCE in the configuration or pass --reference")
    args.out = config.location("RESULTS_ROOT", args.out)
    result = run(**vars(args))
    print(result["class_counts"]["final"], flush=True)


if __name__ == "__main__":
    main()
