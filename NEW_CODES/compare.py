"""Prepare and fit matched paper RTN tiles with CPU and both GPU lineages."""

import argparse
import fcntl
import json
import multiprocessing
import os
import shutil
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

from rtn.runtime import configure_native_environment, spawn_environment

if __name__ == "__main__":
    configure_native_environment()

import numpy as np

from . import compare_data
from .common_fit import PARAMETER_NAMES, holdout_sse
from .stage_resources import Resources


BACKENDS = ("cpu", "gpu_codes", "gpu_codes_w0")
REVIEW_FLAGS = {
    "invalid_covariance": 1,
    "coincident_shifts": 2,
    "relative_error": 4,
    "global_error": 8,
    "invalid_fit": 16,
}


@contextmanager
def output_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("The output directory is busy") from None
        yield


def padded_histograms(hist, ids, count_key):
    offsets = hist["offsets"]
    lengths = offsets[ids + 1] - offsets[ids]
    bins = np.arange(max(lengths, default=0))
    mask = bins[None, :] < lengths[:, None]
    indexes = offsets[ids, None] + bins[None, :]
    packed = indexes[mask]
    x = np.where(mask, hist["left_center"][ids, None] + bins, 0.0)
    counts = np.zeros(mask.shape, dtype=np.uint32)
    counts[mask] = hist[count_key][packed]
    test = np.zeros_like(counts)
    if count_key == "train_counts":
        test[mask] = hist["test_counts"][packed]
    return counts, x, mask, test


def fit_chunk(chunk, backend, sensor, family, options, fit_split):
    counts, x, mask, test, medians = chunk
    if backend == "cpu" or not len(counts):
        from .cpu_fit import fit_batch
        if not len(counts):
            options = {}
    else:
        from .gpu_fit import fit_batch
        options = dict(variant=backend, **options)
    fitted = fit_batch(counts, x, mask, medians, sensor, family, **options)
    if fit_split == "train":
        weighted, unweighted = holdout_sse(test, x, mask, fitted["params"], family)
    else:
        weighted, unweighted = (np.full(len(counts), np.nan) for _ in range(2))
    n_bins = mask.sum(axis=1)
    fitted["heldout_weighted_sse"] = weighted
    fitted["heldout_unweighted_sse"] = unweighted
    fitted["bic"] = fitted["weighted_sse"] + len(PARAMETER_NAMES[family]) * np.log(np.maximum(n_bins, 1))
    return fitted


def _worker_setup():
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        # Fresh worker interpreters already inherit single-thread environment caps.
        return

    # Keep one BLAS thread per independent solver process, including its import.
    global _worker_thread_limit
    _worker_thread_limit = threadpool_limits(limits=1)


def _merge_chunks(directory, chunks):
    values = {}
    for chunk in range(len(chunks)):
        with np.load(directory / f"{chunk:06d}.npz", allow_pickle=False) as archive:
            rows = archive["rows"]
            if not np.array_equal(rows, chunks[chunk]):
                raise ValueError("A checkpoint does not match the candidate batch")
            for key in archive.files:
                if key == "rows":
                    continue
                block = archive[key]
                if key not in values:
                    size = sum(map(len, chunks))
                    values[key] = np.empty((size, *block.shape[1:]), dtype=block.dtype)
                values[key][rows] = block
    return values


def _fit_family(prepared, chosen, medians, chunks, family, config, directory, pool):
    directory.mkdir(parents=True, exist_ok=True)
    count_key = "counts" if config["fit_split"] == "all" else "train_counts"
    jobs = iter(range(len(chunks)))
    pending = {}
    complete = 0

    def checkpoint_path(job):
        return directory / f"{job:06d}.npz"

    def record_progress():
        nonlocal complete
        complete += 1
        if complete == len(chunks) or complete % max(1, (1000 // config["batch_size"])) == 0:
            print(f"{config['backend']} {config['sensor']} {family}G: {complete}/{len(chunks)} chunks", flush=True)

    def inputs(job):
        rows = chunks[job]
        return (*padded_histograms(prepared, chosen[rows], count_key), medians[rows])

    def checkpoint(job, values):
        compare_data.save_npz(checkpoint_path(job), dict(rows=chunks[job], **values), compressed=False)
        record_progress()

    args = (config["backend"], config["sensor"], family, config["backend_options"], config["fit_split"])
    while True:
        while pool is None or len(pending) < 2 * config["workers"]:
            job = next(jobs, None)
            if job is None:
                break
            if checkpoint_path(job).is_file():
                record_progress()
            elif pool is None:
                checkpoint(job, fit_chunk(inputs(job), *args))
            else:
                with spawn_environment():
                    pending[pool.submit(fit_chunk, inputs(job), *args)] = job
        if not pending:
            break
        ready, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in ready:
            job = pending.pop(future)
            checkpoint(job, future.result())
    return _merge_chunks(directory, chunks)


def _select(fit_options, key, *, review_mask=0):
    families = np.asarray(list(fit_options), dtype=np.uint8)
    scores = []
    for family, result in fit_options.items():
        score = result[key]
        eligible = np.isfinite(score)
        if family > 1:
            eligible &= (result["review_flags"] & review_mask) == 0
        scores.append(np.where(eligible, score, np.inf))
    table = np.column_stack(scores)
    classes = families[table.argmin(axis=1)]
    classes[~np.isfinite(table.min(axis=1))] = 0
    return classes


def _review_fit(fitted, family, development, supplied_limit=None):
    errors = fitted["errors"]
    finite = np.isfinite(fitted["weighted_sse"])
    flags = np.zeros(len(finite), dtype=np.uint8)
    flags[~finite] |= REVIEW_FLAGS["invalid_fit"]
    flags[finite & ~fitted["covariance_valid"]] |= REVIEW_FLAGS["invalid_covariance"]
    flags[fitted["coincident_shifts"]] |= REVIEW_FLAGS["coincident_shifts"]
    names = PARAMETER_NAMES[family]
    relative = np.array([name != "center" for name in names])
    magnitude = np.abs(fitted["params"][:, relative])
    flags[np.any(errors[:, relative] > 0.20 * magnitude, axis=1)] |= REVIEW_FLAGS["relative_error"]
    calibration = np.asarray(development & fitted["covariance_valid"])
    if supplied_limit is not None:
        limit = np.asarray(supplied_limit, dtype=np.float64)
        if limit.shape != (len(names),) or not np.isfinite(limit).all():
            raise ValueError("Review calibration does not match the parameter family")
    elif np.any(calibration):
        limit = np.median(errors[calibration], axis=0) + 3 * errors[calibration].std(axis=0)
    else:
        limit = None
    if limit is not None:
        flags[np.any(errors > limit, axis=1)] |= REVIEW_FLAGS["global_error"]
    fitted["review_flags"] = flags
    fitted["review_pass"] = flags == 0 if family > 1 else finite
    return limit.tolist() if limit is not None else None


def _fit_all(hist, base, medians, chunks, families, config, checkpoint, usage):
    results = {}
    pool = None
    try:
        if config["backend"] == "cpu" and config["workers"] > 1:
            pool = ProcessPoolExecutor(max_workers=config["workers"] - 1, initializer=_worker_setup,
                                       mp_context=multiprocessing.get_context("spawn"))
        elif config["backend"] == "cpu":
            _worker_setup()
        for family in families:
            results[family] = _fit_family(hist, base, medians, chunks, family, config,
                                          checkpoint / f"g{family}", pool)
            usage.mark(f"fit_g{family}")
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
            usage.mark("cpu_worker_accounting")
    return results


def fit(prepared, backend, components, out, *, fit_split="all", pixel_split="all",
        workers=1, batch_size=None, review="identifiable", review_calibration=None,
        candidate_limit=None, backend_options=None, execution=None, record_paths=True):
    """Fit the selected components, checkpoint full batches and verify run identity on resume."""
    prepared, out = Path(prepared), Path(out)
    backends = BACKENDS if execution is None else execution.methods
    if backend not in backends or components not in PARAMETER_NAMES or workers < 1:
        raise ValueError("Choose a supported backend, family cap and positive worker count")
    if execution is None and backend != "cpu" and workers != 1:
        raise ValueError("A GPU run uses one coordinator")
    if fit_split not in {"all", "train"} or pixel_split not in {"all", "development", "heldout"}:
        raise ValueError("Choose supported fit and pixel splits")
    if review not in {"none", "identifiable", "paper"}:
        raise ValueError("Unknown covariance review")
    if pixel_split == "heldout" and review == "paper" and review_calibration is None:
        raise ValueError("Held-out paper review requires calibration from a development run")
    if candidate_limit is not None and candidate_limit < 1:
        raise ValueError("Candidate limit must be positive")
    if batch_size is None:
        batch_size = 32 if backend == "cpu" else 256
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if hasattr(os, "sched_getaffinity") and workers > len(os.sched_getaffinity(0)):
        raise ValueError("Worker count exceeds the allocated CPU affinity")

    source = compare_data.read_json(prepared / "metadata.json")
    families = tuple(family for family in PARAMETER_NAMES if family <= components)
    source_digest = compare_data.digest(prepared / "metadata.json")
    calibration = compare_data.read_json(Path(review_calibration)) if review_calibration is not None else None
    options = backend_options or {}
    module_dir = Path(__file__).parent
    sources = ("cpu_fit.py" if backend == "cpu" else "gpu_fit.py",)
    if execution is not None:
        sources = execution.sources(backend)
    source_hashes = {name: compare_data.digest(module_dir / name) for name in
                     ("compare.py", "compare_data.py", "stage_resources.py", "common_fit.py", *sources)}
    config = {
        "backend": backend,
        "sensor": source["sensor"],
        "components": components,
        "fit_split": fit_split,
        "pixel_split": pixel_split,
        "workers": workers,
        "batch_size": batch_size,
        "review": review,
        "review_calibration_sha256": compare_data.digest(Path(review_calibration)) if review_calibration else None,
        "candidate_limit": candidate_limit,
        "backend_options": options,
        "prepared_metadata_sha256": source_digest,
        "source_sha256": source_hashes,
    }
    if not record_paths:
        config["record_paths"] = False
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / ".run-config.json"
    if (out / "metadata.json").exists():
        old = compare_data.read_json(out / "metadata.json")
        if old.get("run_config") != config:
            raise ValueError("Completed output has a different run configuration")
        if compare_data.digest(out / "fits.npz") != old["fits_sha256"]:
            raise ValueError("Completed output no longer matches its fit archive digest")
        return old
    if progress_path.exists():
        if compare_data.read_json(progress_path) != config:
            raise ValueError("Checkpoint belongs to another configuration. Choose a new output directory")
    else:
        compare_data.save_json(progress_path, config)

    with Resources() as usage:
        for name in ("screen.npz", "hist.npz"):
            if compare_data.digest(prepared / name) != source["artifact_sha256"][name]:
                raise ValueError("Prepared data does not match its saved digest")
        with np.load(prepared / "screen.npz", allow_pickle=False) as archive:
            screen = {key: archive[key] for key in ("coords", "sensor_coords", "split", "centered_median")}
        chosen = np.arange(len(screen["coords"]), dtype=np.int64)
        if pixel_split != "all":
            chosen = chosen[screen["split"] == int(pixel_split == "heldout")]
        if candidate_limit is not None and len(chosen) > candidate_limit:
            rng = np.random.Generator(np.random.PCG64(314159))
            chosen = np.sort(rng.choice(chosen, size=candidate_limit, replace=False))
        with np.load(prepared / "hist.npz", allow_pickle=False) as archive:
            hist = {key: archive[key] for key in archive.files}
        lengths = np.diff(hist["offsets"])[chosen]
        by_width = np.argsort(lengths, kind="stable")
        chunks = [by_width[i:i + batch_size] for i in range(0, len(by_width), batch_size)]
        if not chunks:
            chunks = [by_width]
        coords = screen["coords"][chosen]
        medians = screen["centered_median"][coords[:, 0], coords[:, 1]]
        usage.mark("load_shared_inputs")
        if execution is None:
            fitted = _fit_all(hist, chosen, medians, chunks, families, config, out / ".chunks", usage)
        else:
            fitted = execution.fit_all(hist, chosen, medians, lengths, families, config, usage)

        development = screen["split"][chosen] == 0
        review_limits = {}
        if calibration is not None and (calibration["sensor"] != source["sensor"] or
                                        calibration["prepared_metadata_sha256"] != source_digest):
            raise ValueError("Review calibration must use the same prepared sensor tile")
        for family, results in fitted.items():
            previous = calibration["review_limits"].get(str(family)) if calibration is not None else None
            if review == "paper" and pixel_split == "heldout" and previous is None and len(chosen):
                raise ValueError("Development review calibration is missing for a fitted family")
            review_limits[str(family)] = _review_fit(results, family, development, previous)

        initial = _select(fitted, "unweighted_sse")
        bic = _select(fitted, "bic")
        masks = {"none": 0, "identifiable": 3, "paper": 15}
        final = _select(fitted, "bic", review_mask=masks[review])
        arrays = {
            "candidate_index": chosen,
            "coords": coords,
            "sensor_coords": screen["sensor_coords"][chosen],
            "split": screen["split"][chosen],
            "initial_class": initial,
            "bic_class": bic,
            "final_class": final,
            **{f"g{family}_{key}": values for family, result in fitted.items() for key, values in result.items()},
        }
        for family in fitted:
            arrays[f"g{family}_review_pass"] = (np.isfinite(fitted[family]["weighted_sse"]) &
                                                 ((fitted[family]["review_flags"] & masks[review]) == 0)
                                                 if family > 1 else np.isfinite(fitted[family]["weighted_sse"]))
        usage.mark("review_and_select")
        compare_data.save_npz(out / "fits.npz", arrays)
        fits_digest = compare_data.digest(out / "fits.npz")
        usage.mark("write_artifacts")
        diagnostics = {
            str(family): {
                "converged": int(result["converged"].sum()),
                "score_finite": int(np.isfinite(result["weighted_sse"]).sum()),
                "status_counts": {str(int(key)): int(value) for key, value in
                                  zip(*np.unique(result["status"], return_counts=True), strict=True)},
                "review_flag_counts": {name: int(np.count_nonzero(result["review_flags"] & bit))
                                       for name, bit in REVIEW_FLAGS.items()},
                "covariance_valid": int(result["covariance_valid"].sum()),
                "total_nfev": int(result["total_nfev"].sum()),
            } for family, result in fitted.items()
        }
        meta = {
            "schema_version": 1,
            **config,
            "run_config": config,
            "prepared": compare_data.relative(prepared, out) if record_paths else None,
            "candidate_count": len(chosen),
            "fit_families": families,
            "parameter_names": {str(family): PARAMETER_NAMES[family] for family in families},
            "initial_selection": "Lowest unweighted histogram density SSE, with lower family winning ties",
            "bic": "Weighted chi-square plus parameter count times ln(number of included bins)",
            "final_selection": f"Lowest chi2 + k ln(nBins) after {review} covariance review; lower family wins ties",
            "review_flags": REVIEW_FLAGS,
            "review_limits": review_limits,
            "status_encoding": "Positive convergence, zero budget, negative numerical or insufficient data",
            "class_encoding": {"0": "unavailable", **{str(model): f"{model}G" for model in families}},
            "fits_sha256": fits_digest,
            "diagnostics": diagnostics,
            "class_counts": {label: {str(value): int(np.count_nonzero(array == value)) for value in (0, *families)}
                             for label, array in (("initial", initial), ("bic", bic), ("final", final))},
            "resources": usage.summary(),
        }
        if execution is not None:
            meta["execution"] = execution.stats
        compare_data.save_json(out / "metadata.json", meta)
    if execution is None:
        shutil.rmtree(out / ".chunks")
    progress_path.unlink()
    return meta


def prepare_parser(commands):
    parser = commands.add_parser("prepare", help="build the common tile inputs")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--sensor", choices=compare_data.PAPER_TILES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frame-manifest", type=Path)
    parser.add_argument("--source-metadata", type=Path)
    parser.add_argument("--dither-seed", type=int, default=314159)
    parser.add_argument("--split-seed", type=int, default=20261211)
    parser.add_argument("--clip-scale", choices=("pixel", "tile"), default="pixel")
    parser.add_argument("--block-pixels", type=int, default=256)
    parser.add_argument("--force-all", action="store_true")
    parser.add_argument("--allow-nonpaper", action="store_true")


def fit_parser(commands):
    from .gpu_fit import DEFAULT_DTYPE, DEFAULT_MAX_STEPS, DEFAULT_PATIENCE, DEFAULT_STOP_REL

    parser = commands.add_parser("fit", help="fit one implementation against prepared tiles")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--components", type=int, choices=PARAMETER_NAMES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, help="CPU budget including the coordinator")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--fit-split", choices=("all", "train"), default="all")
    parser.add_argument("--pixel-split", choices=("all", "development", "heldout"), default="all")
    parser.add_argument("--review", choices=("none", "identifiable", "paper"), default="identifiable")
    parser.add_argument("--review-calibration", type=Path)
    parser.add_argument("--candidate-limit", type=int)
    parser.add_argument("--max-nfev", type=int, default=400)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--stop-rel", type=float, default=DEFAULT_STOP_REL)
    parser.add_argument("--max-starts", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--dtype", choices=("float32", "float64"), default=DEFAULT_DTYPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser(commands)
    fit_parser(commands)
    options = vars(parser.parse_args())
    command = options.pop("command")
    try:
        with output_lock(options["out"]):
            if command == "prepare":
                result = compare_data.prepare(**options)
                print(json.dumps({key: result[key] for key in ("sensor", "frame_count", "candidate_count",
                                                                 "ad_reject_count")}))
            else:
                backend = options["backend"]
                cpu = {"max_nfev": options.pop("max_nfev")}
                gpu = {key: options.pop(key) for key in
                       ("device", "max_steps", "patience", "stop_rel", "max_starts", "learning_rate", "dtype")}
                if backend != "cpu" and gpu["learning_rate"] is None:
                    from .gpu_fit import LEARNING_RATES
                    gpu["learning_rate"] = LEARNING_RATES[backend]
                result = fit(**options, backend_options=cpu if backend == "cpu" else gpu)
                print(json.dumps({key: result[key] for key in ("sensor", "backend", "class_counts")}))
    except (ValueError, RuntimeError, FileExistsError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
