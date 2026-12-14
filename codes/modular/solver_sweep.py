"""Measure batching on the original 5G work, separate from the accuracy runs."""

import argparse
from pathlib import Path
import time

import numpy as np

from .common_fit import build_case
from .compare import padded_histograms
from .compare_data import digest, read_json, save_json
from .solver_study import _defer, allocation, batches, solve_gpu
from .verify_results import read_arrays


def sweep(reference, camera):
    import torch

    folder = reference / "prepared" / camera
    old = read_json(reference / "fits/r1" / camera / "cpu/metadata.json")
    if digest(folder / "metadata.json") != old["prepared_metadata_sha256"]:
        raise ValueError("Preparation differs from the original CPU study")
    meta = read_json(folder / "metadata.json")
    for name in ("hist.npz", "screen.npz"):
        if digest(folder / name) != meta["artifact_sha256"][name]:
            raise ValueError("The frozen preparation has changed")
    hist = read_arrays(folder / "hist.npz")
    screen = read_arrays(folder / "screen.npz")
    medians = screen["centered_median"][tuple(screen["coords"].T)]
    lengths = np.diff(hist["offsets"])

    def make_case(rows):
        return build_case(*padded_histograms(hist, rows, "counts")[:3], medians[rows], camera, 5)

    measurements = []
    for method, options in (("adam", {"max_steps": 256}), ("trf", {}), ("fused", {})):
        solve_gpu(method, make_case(np.arange(128)), options, score=_defer)
        reference_params = None
        # Reverse the order between cameras. Time the entire tile after the warm-up.
        caps = (512, 1024, 2048, 4096)
        for cap in caps if camera == "c4" else reversed(caps):
            groups = list(batches(lengths, cap, adaptive=True))
            params = np.empty((len(lengths), 8))
            padded = nfev = 0
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for rows in reversed(groups):
                case = make_case(rows)
                fitted, diagnostics = solve_gpu(method, case, options, score=_defer)
                params[rows] = fitted
                nfev += int(diagnostics["total_nfev"].sum())
                padded += int(case.x.size)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            if not np.isfinite(params).all():
                raise RuntimeError("Unavailable fit in batch timing")
            if reference_params is None:
                reference_params = params.copy()
            changed = int((params != reference_params).any(axis=1).sum())
            row = {
                "sensor": camera, "method": method, "family": 5, "options": options,
                "candidate_count": len(lengths), "cap": cap, "groups": len(groups),
                "padding_fraction": padded / int(lengths.sum()) - 1, "wall_seconds": seconds,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "total_nfev": nfev,
                "first_cap": caps[0] if camera == "c4" else caps[-1],
                "different_parameter_rows_vs_first_cap": changed,
            }
            measurements.append(row)
            print(camera, method, cap, round(seconds, 3), changed, flush=True)
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    allocation()
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Use one allocated GPU")
    results = {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__), "measurements": []}
    for camera in ("c4", "c5"):
        results["measurements"].extend(sweep(args.reference, camera))
        save_json(args.out, results)


if __name__ == "__main__":
    main()
