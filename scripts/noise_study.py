"""Tracked paper-tile comparison of symmetric read-noise distributions."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from rtn.runtime import configure_native_environment

if __name__ == "__main__":
    configure_native_environment()

import numpy as np
import scipy

from codes.modular.cluster import Config, JobParser, allocation
from codes.modular.compare_data import digest, read_json, save_json, save_npz
from codes.modular.noise_fit import ORDERS, build_solver, fit, mixture_path, subset
from codes.modular.noise_inputs import load_inputs, all_frames
from codes.modular.noise_scores import KERNELS, scores
from rtn.processing import public_ids
from rtn.tracking import require_submitted_revision, track


def historical_labels(camera, archive, data):
    """Use only the archived final class for post hoc strata. Never seed a new fit with it."""
    evidence = Path("results/modular/fel-blocks-20261214") / camera / "cpu/run.json"
    expected = read_json(evidence)["artifacts"]["refined/fits.npz"]
    if digest(archive) != expected:
        raise ValueError("Archived CPU fit checksum mismatch")
    with np.load(archive, allow_pickle=False) as fits:
        labels = np.zeros((256, 256), dtype=np.uint8)
        labels[tuple(fits["coords"].T)] = fits["final_class"]
    selected = labels.ravel()[data["pixel"]]
    if not np.array_equal(selected > 0, data["reject"]) or not np.isin(selected, (0, 1, 3, 5)).all():
        raise ValueError("Archived classes do not align with frozen AD coordinates")
    return selected, expected


def score_chunks(data, params, kernel, workers):
    def score_chunk(pair):
        a, b = pair
        lo, hi = data["offsets"][[a, b]]
        block = dict(left=data["left"][a:b], train=data["train"][lo:hi], test=data["test"][lo:hi],
                     offsets=data["offsets"][a:b+1] - lo)
        return scores(block, params[a:b], kernel)

    parts = [(a, min(a + 1024, len(params))) for a in range(0, len(params), 1024)]
    with ThreadPoolExecutor(workers) as pool:
        chunks = list(pool.map(score_chunk, parts))
    result = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("Nonfinite predictive scores")
    return result


def compare(data, camera, out, workers, ids):
    """Single fit everywhere, then all paired alternatives for both AD rejection sets."""
    start = perf_counter()
    solver = build_solver(out)
    mixed = data["reject"] | data["train_reject"]
    subset_data = subset(data, mixed)
    timing = dict(setup_s=perf_counter()-start, fit_s=0., score_s=0., write_s=0.)
    records = {}
    for kernel in KERNELS:
        start = perf_counter()
        single = fit(solver, data, camera, kernel, 1, workers)
        single_s = perf_counter() - start
        start = perf_counter()
        fits = mixture_path(solver, subset_data, camera, kernel, workers, single[0][mixed])
        mixtures_s = perf_counter() - start
        timing["fit_s"] += single_s + mixtures_s
        timing[kernel] = dict(single_s=single_s, mixtures_s=mixtures_s)
        for order in ORDERS:
            selected = mixed if order > 1 else np.ones_like(mixed)
            packed = subset_data if order > 1 else data
            name = f"{kernel}-{order}"
            params, status = single if order == 1 else fits[order]
            start = perf_counter()
            score = score_chunks(packed, params, kernel, workers)
            score_time = perf_counter()-start
            if order > 1 and np.any(score["train_nll"] > prior_loss + 1e-6):
                raise ArithmeticError("Training objective regressed against embedded lower order")
            prior_loss = score["train_nll"][mixed] if order == 1 else score["train_nll"]
            start = perf_counter()
            archive = out / (name + ".npz")
            save_npz(archive, dict(**ids, pixel=data["pixel"][selected], params=params, status=status,
                                   **score), compressed=False)
            records[name] = dict(sha256=digest(archive), rows=len(status),
                                 iteration_limit=int((status == -1).sum()), stalled=int((status == -2).sum()),
                                 embedded=int((status == 0).sum()), score_s=score_time,
                                 mean_tv=float(score["tv"].mean()), mean_nll=float(score["nll"].mean()))
            timing["write_s"] += perf_counter()-start
            timing["score_s"] += score_time
            print(name, len(status), round(score_time, 3), flush=True)
    return records, timing


def bundle(out, data, meta, records):
    """Retain the per-pixel fit table for the offline viewer, outside Git."""
    arrays = dict(historical=data["historical"], median=data["median"],
                  metadata=np.array(json.dumps(meta, allow_nan=False)))
    for key, record in records.items():
        path = out / (key + ".npz")
        if digest(path) != record["sha256"]:
            raise ValueError("Bundle fit digest changed")
        with np.load(path, allow_pickle=False) as archive:
            arrays[key.replace("-", "_")] = np.column_stack(
                [archive[k] for k in ("params", "train_nll", "tv", "status")])
    target = out / "bundle.npz"
    save_npz(target, arrays, compressed=False)
    return digest(target)


def main():
    parser = JobParser(description=__doc__)
    parser.add_argument("camera", choices=["c4", "c5"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("historical", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--all-frames", action="store_true")
    args = parser.parse_args()
    config = Config.load()
    config.require_allocation(scheduled=True)
    workers = min(6, allocation())
    cohort = "all-frames" if args.all_frames else "pilot" if args.pilot else "holdout"
    job = os.environ["RTN_JOB_ID"]
    out = config.result_path(Path(job) / args.camera)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    note = ("Fit full frame counts for the individual pixel viewer. Residuals are in sample." if args.all_frames
            else "Include stack hashing, training AD, seven kernels, four orders and held out scoring.")
    with track("noise-fit", note,
               output=out, config=config, workers=workers, threads_per_worker=1, camera=args.camera,
               cohort=cohort, cpus=workers, gpus=0, images_read=0, blocks=1, method="paired-mle",
               workload="Four central rows" if args.pilot else "Full paper tile",
               submitted_commit=os.environ["RTN_SUBMITTED_COMMIT"]) as row:
        require_submitted_revision(row)
        ids = public_ids(row)
        start = perf_counter()
        if args.all_frames:
            data, meta = all_frames(args.camera, args.raw, args.prepared)
        else:
            data, meta = load_inputs(args.camera, args.raw, args.prepared, args.pilot)
        meta["cohort"] = cohort
        data["historical"], meta["historical_sha256"] = historical_labels(args.camera, args.historical, data)
        row.update(prepare_s=perf_counter()-start, frames=meta["frame_count"], pixels=len(data["pixel"]),
                   candidates=int((data["reject"] | data["train_reject"]).sum()))
        save_npz(out / "inputs.npz", dict(**data, **ids), compressed=False)
        meta.update(ids, commit=row["commit"], inputs_sha256=digest(out / "inputs.npz"),
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    compiler=subprocess.check_output(["c++", "-dumpfullversion"], text=True).strip())
        records, timing = compare(data, args.camera, out, workers, ids)
        row.update(fit_s=timing["fit_s"])
        if args.all_frames:
            meta["bundle_sha256"] = bundle(out, data, meta, records)
        save_json(out / "study.json", dict(**meta, timing=timing, records=records))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Keep host paths and command arguments out of scheduler output.
        import traceback
        for entry in traceback.extract_tb(exc.__traceback__):
            print(Path(entry.filename).name, entry.lineno, entry.name, file=sys.stderr)
        sys.exit(f"Noise study failed ({type(exc).__name__})")
