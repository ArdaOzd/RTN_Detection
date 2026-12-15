"""Replay a frozen second-round policy against a completed matched RTN fit."""

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import replace
from pathlib import Path

from rtn.runtime import configure_native_environment

if __name__ == "__main__":
    configure_native_environment()

import numpy as np

from .archive_cache import read_prepared
from .common_fit import PARAMETER_NAMES, build_case, holdout_sse, score_fit
from .compare import REVIEW_FLAGS, _review_fit, _select, _worker_setup, output_lock, padded_histograms
from .compare_data import digest, read_json, relative, save_json, save_npz
from .cluster import Config, cpu_capacity
from .nested_selector import NESTED_FLAGS
from .polish_dev import _fit
from .residual_selector import RESIDUAL_FLAGS
from .science import _read_archive, _read_fit
from .selection import TRIAL_KIND, RefitSelection, encode_policy, legacy_selector, read_policy
from .solver_study import SOURCES, _defer, allocation, batches, solve_gpu
from .stage_resources import Resources
from .worker_pool import fit_pool


REVIEW_MASK = {"none": 0, "identifiable": 3, "paper": 15}
ABSOLUTE_TOLERANCE = RELATIVE_TOLERANCE = 1e-8
_CHUNK_CACHE_BYTES = 64 * 1024**2


def _scan(case, rows, payload, selector):
    starts, trigger, costs = selector.scan(case, payload)
    scan = dict(scan_rows=rows, scan_seed_weighted_sse=costs, scan_trigger_flags=trigger)
    scan.update({key: values for key, values in payload.items() if key.startswith("scan_") and key not in scan})
    selected = np.flatnonzero(trigger)
    if not len(selected):
        return dict(rows=rows[:0], **scan)
    return dict(rows=rows[selected], trigger_flags=trigger[selected], starts=starts[selected],
                seed_weighted_sse=costs[selected], **scan)


def _scan_trial(rows, arrays, medians, payload, family, selector, options):
    case = build_case(*arrays[:3], medians, options["sensor"], family)
    return _scan(case, rows, payload, selector)


def _finish_trial(rows, batch, test, options, result):
    family = batch.family
    if options["fit_split"] == "train":
        weighted, unweighted = holdout_sse(test, batch.x, batch.mask, result["params"], family)
    else:
        weighted = np.full(len(rows), np.nan)
        unweighted = weighted.copy()
    result["heldout_weighted_sse"] = weighted
    result["heldout_unweighted_sse"] = unweighted
    n_bins = batch.mask.sum(axis=1)
    result["bic"] = result["weighted_sse"] + len(PARAMETER_NAMES[family]) * np.log(n_bins)
    limits = options.get("review_limits", {}).get(str(family))
    _review_fit(result, family, np.zeros(len(rows), dtype=bool), limits)
    result["review_pass"] = np.isfinite(result["weighted_sse"]) & (
        (result["review_flags"] & REVIEW_MASK[options["review"]]) == 0
    )
    return dict(rows=rows, **result)


def _score_trial(rows, batch, test, options, params, details):
    return _finish_trial(rows, batch, test, options, score_fit(batch, params, **details))


def _trial(rows, arrays, medians, payload, family, selector, options):
    case = build_case(*arrays[:3], medians, options["sensor"], family)
    scanned = _scan(case, rows, payload, selector)
    if not len(scanned["rows"]):
        return scanned
    selected = scanned["scan_trigger_flags"] != 0
    batch = replace(case, **{key: getattr(case, key)[selected] for key in ("x", "y", "weights", "mask",
                                                                          "lower", "upper", "eligible")},
                    starts=scanned["starts"])
    scored = _finish_trial(scanned["rows"], batch, arrays[3][selected], options, _fit(batch, options))
    return {**scanned, **scored}


def _run_chunks(groups, out, schedule, pool, workers, label, *, scanned):
    out.mkdir(parents=True, exist_ok=True)
    jobs = iter(enumerate(groups))
    pending = {}
    fresh = {}
    remaining = _CHUNK_CACHE_BYTES
    finished = 0

    def path(job):
        return out / f"{job:06d}.npz"

    def record():
        nonlocal finished
        finished += 1
        if finished == len(groups) or finished % 20 == 0:
            print(f"{label}: {finished}/{len(groups)} chunks", flush=True)

    def validate(block, rows):
        chunk_rows = block["scan_rows"] if scanned else block["rows"]
        if not np.array_equal(chunk_rows, rows) or (scanned and not np.isin(block["rows"], rows).all()):
            raise ValueError("A refinement checkpoint does not match its saved batch")

    def checkpoint(job, block):
        nonlocal remaining
        arrays = {key: np.asarray(values) for key, values in block.items()}
        if any(values.dtype.hasobject for values in arrays.values()):
            raise ValueError("Refinement checkpoints cannot contain object arrays")
        validate(arrays, groups[job])
        save_npz(path(job), arrays, compressed=False)
        size = sum(values.nbytes for values in arrays.values())
        if size <= remaining:
            # Snapshot reused selector buffers and avoid retaining large backing arrays through views.
            fresh[job] = {key: values.copy(order="A") for key, values in arrays.items()}
            remaining -= size
        record()

    while True:
        while pool is None or len(pending) < 2 * workers:
            item = next(jobs, None)
            if item is None:
                break
            job, rows = item
            if path(job).exists():
                record()
            else:
                function, args = schedule(rows)
                if pool is None:
                    checkpoint(job, function(*args))
                else:
                    pending[pool.submit(function, *args)] = job
        if not pending:
            break
        ready, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in ready:
            job = pending.pop(future)
            checkpoint(job, future.result())

    # File member order follows the original batch order, even when workers finish out of order.
    blocks = {}
    for job, rows in enumerate(groups):
        block = fresh.pop(job, None)
        if block is None:
            block = _read_archive(out, path(job).name)
            validate(block, rows)
        for key, values in block.items():
            blocks.setdefault(key, []).append(values)
    if not blocks:
        return {"rows": np.empty(0, dtype=np.int64)}
    combined = {key: np.concatenate(parts) for key, parts in blocks.items()}
    blocks.clear()
    row_order = np.argsort(combined["rows"])
    scan_order = np.argsort(combined["scan_rows"]) if scanned else None
    return {key: values[scan_order if key.startswith("scan_") else row_order] for key, values in combined.items()}


def _run_strategy(base, hist, medians, groups, anchors, anchor_kind, family, kind, settings, options,
                  out, pool, workers, batch_size):
    selector = legacy_selector(family, kind, settings)
    return _run_selector(base, hist, medians, groups, anchors, anchor_kind, family, selector, options,
                         out, pool, workers, batch_size)


def _run_selector(base, hist, medians, groups, anchors, anchor_kind, family, selector, options,
                  out, pool, workers, batch_size):
    count_key = "counts" if options["fit_split"] == "all" else "train_counts"
    backend = options["backend"]
    scan_only = "execution" in options and backend != "cpu"
    label = f"{options['sensor']} {backend} {family}G {selector.name}"

    def scan_schedule(rows):
        payload = selector.payload(base, rows, family, anchors, anchor_kind)
        args = (rows, padded_histograms(hist, base["candidate_index"][rows], count_key), medians[rows],
                payload, family, selector, options)
        return (_scan_trial if scan_only else _trial), args

    if not scan_only:
        return _run_chunks(groups, out, scan_schedule, pool, workers, label, scanned=True)

    scanned = _run_chunks(groups, out / "scan", scan_schedule, pool, workers, label + " scan", scanned=True)
    selected = scanned["rows"]
    if not len(selected):
        return scanned
    widths = np.diff(hist["offsets"])[base["candidate_index"][selected]]
    # Fill device batches from the selected rows across all scan chunks. Width
    # ordering limits padding without creating small batches at width boundaries.
    fit_groups = [selected[part] for part in batches(widths, batch_size, adaptive=False)]

    def fit_schedule(rows):
        counts, x, mask, test = padded_histograms(hist, base["candidate_index"][rows], count_key)
        case = build_case(counts, x, mask, medians[rows], options["sensor"], family)
        case = replace(case, starts=scanned["starts"][np.searchsorted(selected, rows)])
        params, details = solve_gpu(backend, case, options["backend_options"], score=_defer)
        return _score_trial, (rows, case, test, options, params, details)

    scored = _run_chunks(fit_groups, out / "fit", fit_schedule, pool, workers, label + " fit", scanned=False)
    return {**scanned, **scored}


def _improves(new, previous):
    tolerance = np.maximum(ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE * previous)
    return np.isfinite(new) & (~np.isfinite(previous) | (new < previous - tolerance))


def _merge_trials(result, family, trials, trial_kinds):
    prefix = f"g{family}_"
    metrics = {key.removeprefix(prefix): key for key in result if key.startswith(prefix)}
    original = result[prefix + "weighted_sse"].copy()
    objective = original.copy()
    anchors = result[prefix + "params"].copy()
    best_raw_kind = np.zeros(len(original), dtype=np.uint8)
    installed_kind = best_raw_kind.copy()
    triggered = np.zeros(len(original), dtype=bool)
    stats = {}
    for kind, trial in trials.items():
        rows = trial["rows"]
        triggered[rows] = True
        if not len(rows):
            stats[kind] = {"attempted": 0, "scanned": len(trial.get("scan_rows", ())),
                           "objective_improved_vs_baseline": 0, "trigger_counts": {}, "extra_nfev": 0}
            continue

        winner = _improves(trial["weighted_sse"], objective[rows])
        raw_rows = rows[winner]
        objective[raw_rows] = trial["weighted_sse"][winner]
        anchors[raw_rows] = trial["params"][winner]
        best_raw_kind[raw_rows] = trial_kinds[kind]

        improves_baseline = _improves(trial["weighted_sse"], original[rows])
        improves_incumbent = _improves(trial["weighted_sse"], result[prefix + "weighted_sse"][rows])
        trial_pass = trial["review_pass"]
        incumbent_pass = result[prefix + "review_pass"][rows]
        apply = improves_baseline & ((trial_pass & ~incumbent_pass) |
                                     ((trial_pass == incumbent_pass) & improves_incumbent))
        replace_rows = rows[apply]
        for field, column in metrics.items():
            result[column][replace_rows] = trial[field][apply]
        installed_kind[replace_rows] = trial_kinds[kind]
        stats[kind] = {
            "attempted": len(rows),
            "scanned": len(trial["scan_rows"]),
            "objective_improved_vs_baseline": int(improves_baseline.sum()),
            "trigger_counts": {str(int(value)): int((trial["trigger_flags"] == value).sum())
                               for value in np.unique(trial["trigger_flags"])},
            "extra_nfev": int(trial["total_nfev"].sum()),
            "status_counts": {str(int(value)): int((trial["status"] == value).sum())
                              for value in np.unique(trial["status"])},
        }
    r2 = f"r2_g{family}_"
    result.update({
        r2 + "triggered": triggered,
        r2 + "accepted": installed_kind != 0,
        r2 + "objective_improved": best_raw_kind != 0,
        r2 + "trial_kind": installed_kind,
        r2 + "objective_kind": best_raw_kind,
        r2 + "best_weighted_sse": objective,
    })
    return anchors, stats


def _apply(base, hist, medians, groups, selectors, trial_kinds, config, baseline_meta, checkpoint, usage):
    result = {key: values.copy() for key, values in base.items()}
    workers = config["workers"]
    cpu = baseline_meta["backend"] == "cpu"
    cpu_study = cpu and "execution" in baseline_meta
    pool_size = 0
    if selectors and groups:
        if workers > 1:
            pool_size = workers if cpu_study else workers - 1
        elif cpu:
            _worker_setup()
    archived, diagnostics = {}, {}
    try:
        with fit_pool(pool_size) as pool:
            anchors = base["g1_params"]
            anchor_kind = np.zeros(len(anchors), dtype=np.uint8)
            for family in (3, 5):
                if family not in baseline_meta["fit_families"]:
                    continue
                trials = {}
                for selector in selectors:
                    if family not in selector.families:
                        continue
                    kind = selector.name
                    trial = _run_selector(base, hist, medians, groups, anchors, anchor_kind, family, selector,
                                          baseline_meta, checkpoint / f"g{family}_{kind}", pool, workers,
                                          config["batch_size"])
                    trials[kind] = trial
                    archived.update({f"g{family}_{kind}_{key}": values for key, values in trial.items()})
                    usage.mark(f"g{family}_{kind}")
                anchors, diagnostics[str(family)] = _merge_trials(result, family, trials, trial_kinds)
                anchor_kind = result[f"r2_g{family}_objective_kind"]
    finally:
        if pool_size:
            usage.mark("cpu_worker_accounting")
    return result, archived, diagnostics


def _labels_and_diagnostics(result, base, meta):
    models = {k: {key.removeprefix(f"g{k}_"): result[key] for key in result if key.startswith(f"g{k}_")}
              for k in meta["fit_families"]}
    label_scores = {
        "initial": _select(models, "unweighted_sse"),
        "bic": _select(models, "bic"),
        "final": _select(models, "bic", review_mask=REVIEW_MASK[meta["review"]]),
    }
    result.update({kind + "_class": scores for kind, scores in label_scores.items()})
    result["r2_triggered"] = np.zeros(len(base["coords"]), dtype=bool)
    diagnostics = {}
    for family, rows in models.items():
        if family > 1:
            result["r2_triggered"] |= result[f"r2_g{family}_triggered"]
        diagnostics[str(family)] = {
            "converged": int(rows["converged"].sum()),
            "score_finite": int(np.isfinite(rows["weighted_sse"]).sum()),
            "status_counts": {str(int(value)): int((rows["status"] == value).sum()) for value in np.unique(rows["status"])},
            "review_flag_counts": {name: int(np.count_nonzero(rows["review_flags"] & bit))
                                   for name, bit in REVIEW_FLAGS.items()},
            "covariance_valid": int(rows["covariance_valid"].sum()),
            "total_nfev": int(rows["total_nfev"].sum()),
        }
    counts = {kind: {str(value): int(np.count_nonzero(scores == value)) for value in (0, *models)}
              for kind, scores in label_scores.items()}
    transition = np.column_stack((base["final_class"], result["final_class"]))
    labels, totals = np.unique(transition, axis=0, return_counts=True)
    moves = {f"{int(a)}_to_{int(b)}": int(count) for (a, b), count in zip(labels, totals, strict=True)}
    return counts, diagnostics, moves


def _resource_totals(base, refinement):
    def peak(field):
        values = [stage[field] for stage in (base, refinement) if stage.get(field) is not None]
        return max(values, default=None)

    def cuda_peak(field):
        values = [stage["cuda_allocator"][field] for stage in (base, refinement) if stage.get("cuda_allocator")]
        return max(values, default=None)

    return {
        "wall_seconds": base["wall_seconds"] + refinement["wall_seconds"],
        "cpu_seconds": base["cpu_seconds"] + refinement["cpu_seconds"],
        "process_tree_peak_pss_bytes": peak("process_tree_peak_pss_bytes"),
        "process_tree_peak_rss_bytes": peak("process_tree_peak_rss_bytes"),
        "cuda_max_allocated_bytes": cuda_peak("max_allocated_bytes"),
        "cuda_max_reserved_bytes": cuda_peak("max_reserved_bytes"),
    }


def _solver_options(meta):
    settings = meta["backend_options"]
    if "execution" in meta:
        return dict(settings)
    if meta["backend"] == "cpu":
        return {"max_nfev": 400, **settings}
    from .gpu_fit import DEFAULT_DTYPE, DEFAULT_MAX_STEPS, DEFAULT_PATIENCE, DEFAULT_STOP_REL, LEARNING_RATES

    return {
        "device": "cuda", "dtype": DEFAULT_DTYPE, "max_steps": DEFAULT_MAX_STEPS,
        "patience": DEFAULT_PATIENCE, "stop_rel": DEFAULT_STOP_REL, **settings,
        "learning_rate": settings.get("learning_rate") or LEARNING_RATES[meta["backend"]],
    }


def refine(prepared, baseline, policy_path, out, *, scope=None, workers=None, batch_size=None, max_rows=None,
           record_paths=True):
    """Run R2 with a policy file or a configured RefitSelection."""
    site = Config.load()
    scheduler = site.require_allocation()
    with output_lock(out), Resources() as usage:
        base, meta = _read_fit(prepared, baseline)
        if meta.get("refinement_round") is not None:
            raise ValueError("This runner expects a first-round fit as its baseline")
        study = "execution" in meta
        backend = meta["backend"]
        gpu_study = study and backend != "cpu"
        if backend != "cpu":
            site.require_allocation(cuda=True)
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.reset_peak_memory_stats()
        if study and backend not in SOURCES:
            raise ValueError("Unknown solver-study backend")
        scope = ("all" if study else "development") if scope is None else scope
        if scope not in {"all", "development", "heldout"}:
            raise ValueError("Choose a supported refinement scope")
        if max_rows is not None and (max_rows < 1 or scope != "development"):
            raise ValueError("A positive sampling limit can apply only to development")
        if study:
            grant = allocation()
            workers = (min(grant, 4) if gpu_study else grant) if workers is None else workers
        else:
            grant = allocation() if scheduler else cpu_capacity()
            workers = 1 if workers is None else workers
        if workers > grant:
            limit = "scheduler CPU grant" if study or scheduler else "effective CPU capacity"
            raise ValueError(f"Worker count exceeds the {limit}")
        if workers < 1 or (backend != "cpu" and not study and workers != 1):
            raise ValueError("Use a positive CPU budget or one GPU coordinator")
        batch_size = meta["batch_size"] if batch_size is None else batch_size
        if batch_size < 1:
            raise ValueError("Use a positive batch size")
        if gpu_study:
            batch_size = min(batch_size, 2048)
        families = meta["fit_families"]
        if isinstance(policy_path, RefitSelection):
            selection = policy_path
            policy = selection.to_policy(families)
            policy_bytes = encode_policy(policy)
        else:
            policy_bytes = Path(policy_path).read_bytes()
            policy = json.loads(policy_bytes)
            selection = RefitSelection.from_policy(policy, families)
        policy_digest = hashlib.sha256(policy_bytes).hexdigest()
        selectors = selection.active_selectors(families)
        trial_kinds = {**TRIAL_KIND, **{selector.name: selector.trial_kind for selector in selectors}}
        trigger_flags = {"nested": NESTED_FLAGS, "residual": RESIDUAL_FLAGS,
                         **{selector.name: selector.trigger_flags for selector in selectors}}
        meta["backend_options"] = _solver_options(meta)
        source_names = (
            "refine.py", "compare.py", "compare_data.py", "archive_cache.py", "stage_resources.py",
            "worker_pool.py", "common_fit.py", "polish_dev.py", "seed_dev.py", "science.py", "cpu_fit.py", "gpu_fit.py",
            "selection.py", "nested_selector.py", "residual_selector.py", "selector_math.py",
        )
        if study:
            source_names += ("solver_study.py", *SOURCES[backend])
        sources = {name: digest(Path(__file__).parent / name) for name in source_names}
        sources.update(selection.extra_source_hashes(families))
        config = {
            "baseline_metadata_sha256": digest(baseline / "metadata.json"),
            "baseline_fits_sha256": meta["fits_sha256"], "prepared_metadata_sha256": meta["prepared_metadata_sha256"],
            "policy": policy, "policy_sha256": policy_digest, "source_sha256": sources,
            "backend_options": meta["backend_options"],
            "scope": scope, "max_rows": max_rows, "batch_size": batch_size, "workers": workers,
            "absolute_tolerance": ABSOLUTE_TOLERANCE, "relative_tolerance": RELATIVE_TOLERANCE,
        }
        if not record_paths:
            config["record_paths"] = False
        fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if (out / "metadata.json").exists():
            saved = read_json(out / "metadata.json")
            if saved.get("refinement_fingerprint") != fingerprint:
                raise ValueError("Completed refinement output has a different configuration")
            for name, key in (("fits.npz", "fits_sha256"), ("trials.npz", "trials_sha256")):
                if digest(out / name) != saved[key]:
                    raise ValueError("Completed refinement archive no longer matches its digest")
            return saved
        config_path = out / ".refinement-config.json"
        if config_path.exists():
            if read_json(config_path) != config:
                raise ValueError("Refinement checkpoint belongs to another configuration")
        else:
            save_json(config_path, config)

        source = read_json(prepared / "metadata.json")
        screen, hist = read_prepared(prepared, source, error="Shared inputs do not match their recorded digests")
        ids = base["candidate_index"]
        if any(not np.array_equal(base[key], screen[key][ids]) for key in ("coords", "sensor_coords", "split")):
            raise ValueError("Baseline candidates differ from their shared preparation")
        rows = np.arange(len(ids)) if scope == "all" else np.flatnonzero(base["split"] == (scope == "heldout"))
        if max_rows is not None and len(rows) > max_rows:
            rows = np.sort(np.random.default_rng(policy["seed"]).choice(rows, max_rows, replace=False))
        order = np.argsort(np.diff(hist["offsets"])[ids[rows]], kind="stable")
        scan_size = min(batch_size, 256) if gpu_study else batch_size
        groups = [rows[order[i:i + scan_size]] for i in range(0, len(order), scan_size)]
        medians = screen["centered_median"][base["coords"][:, 0], base["coords"][:, 1]]
        usage.mark("load_shared_inputs")
        checkpoint = out / ".refinement-chunks"
        checkpoint.mkdir(exist_ok=True)
        result, trials, diagnostics = _apply(base, hist, medians, groups, selectors, trial_kinds,
                                             config, meta, checkpoint, usage)
        counts, fit_diagnostics, moves = _labels_and_diagnostics(result, base, meta)
        usage.mark("review_and_select")
        save_npz(out / "fits.npz", result)
        save_npz(out / "trials.npz", trials)
        fits_digest, trials_digest = (digest(out / filename) for filename in ("fits.npz", "trials.npz"))
        usage.mark("write_artifacts")
        incremental = usage.summary()
        summary = {
            **meta,
            "prepared": relative(prepared, out) if record_paths else None,
            # A sibling stage has a fixed, portable name even with external paths suppressed.
            "baseline": relative(baseline, out) if record_paths or baseline == out.parent / "initial" else None,
            "baseline_metadata_sha256": config["baseline_metadata_sha256"],
            "baseline_fits_sha256": config["baseline_fits_sha256"],
            "refinement_round": 2, "refinement_scope": scope, "refinement_candidate_count": len(rows),
            "refinement_fingerprint": fingerprint, "refinement_config": config,
            "refinement_policy_sha256": config["policy_sha256"],
            "source_sha256": sources, "workers": workers, "batch_size": batch_size,
            "refinement_objective": "Strict weighted SSE improvement over the stored candidate using the frozen tolerance",
            "refinement_incumbent": "Among strict improvements and the incumbent, use the lowest objective within the best review eligibility",
            "refinement_trial_kinds": trial_kinds, "nested_trigger_flags": NESTED_FLAGS,
            "residual_trigger_flags": RESIDUAL_FLAGS, "refinement_trigger_flags": trigger_flags,
            "trigger_score": "Weighted SSE of raw proposed starts on the same fit histogram and its original bin uncertainties",
            "refinement_anchor": "G3 residual starts use own R1 1G; G5 uses own raw-objective-best G3 after R2, even if review keeps another G3",
            "class_counts": counts, "r1_to_r2_final_classes": moves,
            "diagnostics": fit_diagnostics, "refinement_diagnostics": diagnostics,
            "fits_sha256": fits_digest, "trials_sha256": trials_digest,
            "resources": incremental, "baseline_resources": meta["resources"],
            "cumulative_resources": _resource_totals(meta["resources"], incremental),
        }
        save_json(out / "metadata.json", summary)
        shutil.rmtree(checkpoint)
        config_path.unlink()
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", choices=("all", "development", "heldout"),
                        help="defaults to all for solver-study runs and development for legacy runs")
    parser.add_argument("--workers", type=int,
                        help="solver-study defaults to the full CPU grant or up to 4 with a GPU")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-rows", type=int, help="sample a smaller development-only run")
    args = parser.parse_args()
    try:
        result = refine(args.prepared, args.baseline, args.policy, args.out, scope=args.scope,
                        workers=args.workers, batch_size=args.batch_size, max_rows=args.max_rows)
    except (ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps({key: result[key] for key in ("sensor", "backend", "class_counts", "r1_to_r2_final_classes")}))


if __name__ == "__main__":
    main()
