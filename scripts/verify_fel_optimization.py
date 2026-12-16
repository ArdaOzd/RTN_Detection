"""Verify paired FEL solver measurements against frozen inputs and historical receipts.

Run inside a CPU allocation with the same RTN_EXPERIMENT_ID as the solver jobs.
Both runs must reproduce the historical archive hashes and pass independent
reconstruction of the scientific outputs.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtn.runtime import configure_native_environment

if __name__ == "__main__":
    configure_native_environment()

import numpy as np

from codes.modular.cluster import Config, JobParser, allocation
from codes.modular.compare_data import digest, read_json
from codes.modular.solver_metrics import ARTIFACT_ERRORS, FROZEN_POLICY
from codes.modular.verify_results import FIT_COLUMNS, require, verify_ingest, verify_manifest
from rtn.processing import LEDGER, public_ids, read, validate_row
from rtn.tracking import link, require_submitted_revision, track
from scripts.analysis_integrity import compare
from scripts.benchmark_blocks import BLOCKS, METHODS, gpu_summary
from scripts.compare_fel_blocks import PHASES, STAGE_METRICS, load_reference, numeric_fields, summarize_run


HISTORY = LEDGER.parent / "modular/fel-blocks-20261214"
ARCHIVES = {"initial": "initial/fits.npz", "refined": "refined/fits.npz", "trials": "refined/trials.npz"}
ARMS = ("before", "after")
CHECK_ERRORS = ARTIFACT_ERRORS + (AttributeError, ArithmeticError, np.linalg.LinAlgError)
MEASUREMENTS = (
    "workers", "threads_per_worker", "processes", "peak_threads", "elapsed_s", "cpu_s", "avg_cpus",
    "fit_s", "refine_s", "peak_ram_mib", "ram_sample_ms", "gpus_used", "gpu_avg_pct", "gpu_peak_pct",
    "gpu_sample_ms", "vram_mib", "peak_vram_mib", "ram_mib", "reserved_s", "gpus",
)
FIT_FIELDS = set(FIT_COLUMNS) | set(
    "params errors covariance active_bounds review_flags starts_attempted starts_converged total_nfev "
    "triggered accepted objective_improved trial_kind objective_kind best_weighted_sse rows starts "
    "trigger_flags seed_weighted_sse scan_rows scan_anchor_kind scan_seed_weighted_sse scan_trigger_flags".split()
)


def _field(key):
    if key in {"candidate_index", "coords", "sensor_coords", "split", "initial_class", "bic_class",
               "final_class", "r2_triggered"}:
        return key
    suffix = re.sub(r"^(?:r2_)?g[135]_(?:(?:nested|residual)_)?", "", key)
    return key if suffix in FIT_FIELDS else "other"


def _archive_drift(arrays, *, screen_fields=()):
    """Keep comparison statistics without publishing paths or arbitrary member names."""
    drift = []
    for array in arrays:
        if array["status"] == "equal":
            continue
        key = array["name"]
        field = key if key in screen_fields else _field(key)
        drift.append(dict(field=field, **{k: v for k, v in array.items() if k not in ("path", "name")}))
    return drift


def _historical(history, camera, method):
    name = f"{camera}/{method}/run.json"
    expected, = [line.split()[0] for line in (history / "checksums.sha256").read_text().splitlines()
                 if line.split()[1:] == [name]]
    require(digest(history / name) == expected, "historical receipt changed")
    old = read_json(history / name)
    require(old["status"] == "complete" and old["recipe"]["sensor"] == camera
            and old["recipe"]["method"] == method and old["recipe"]["reuse_prepared"] is True,
            "wrong historical receipt")
    require(all(re.fullmatch("[0-9a-f]{64}", old["artifacts"][key]) for key in ARCHIVES.values()),
            "missing historical hashes")
    return old


def _prepared(reference, camera):
    directory = reference / "prepared" / camera
    prepared, info = load_reference(directory, camera)
    require(info["candidate_count"] == BLOCKS[camera][2], "wrong candidate count")
    inputs = reference / "inputs" / camera
    verify_manifest(directory, prepared.metadata, inputs / "frames.jsonl", paper=False)
    verify_ingest(directory, prepared.metadata, inputs / "tile.json", paper=False)
    return prepared, {key: info[key] for key in (
        "shape", "origin", "candidate_count", "ordered_frame_manifest_sha256", "raw_sha256",
        "prepared_metadata_sha256", "source_metadata_sha256", "artifact_sha256",
    )}


def _archive(left, right, path, historical):
    """Compare even if an enclosing receipt is stale or a stage fails reconstruction."""
    diff = compare(left / path, right / path)
    name = Path(path).name
    data = {arm: diff[arm]["files"][name] for arm in ARMS}
    return {
        "sha256": {**{arm: record["sha256"] for arm, record in data.items()}, "historical": historical},
        "bytes": {arm: record["size"] for arm, record in data.items()},
        "arrays": len(diff["arrays"]), "drift": _archive_drift(diff["arrays"]),
        "exact": diff["identical"] and diff["bitwise_equal"],
    }


def _measurements(directory, record, camera, method):
    row, = read(directory / "processing.jsonl")
    validate_row(row)
    timing = read_json(directory.with_suffix(".timing.json"))
    ids = public_ids(row)
    require(set(ids) == {"experiment_id", "job_id", "run_id"} and ids == public_ids(record) == public_ids(timing),
            "inconsistent run identity")
    require(row["kind"] == "run" and row["stage"] == "fit-refine" and row["site"] == "fel"
            and row["frames"] == BLOCKS[camera][0] and row["candidates"] == BLOCKS[camera][2]
            and row["blocks"] == 1 and row["images_read"] == 0
            and row["method"] == method and row["camera"] == camera and row["status"] == "completed"
            and row["exit_code"] == timing["exit_code"] == 0, "wrong measurement")
    require(row["commit"] == record["revision"]["commit"] and len(row["commit"]) == 40
            and row["source_dirty"] is record["revision"]["source_changes"] is False, "unverified source")
    sources = json.dumps(record["source_sha256"], sort_keys=True, separators=(",", ":")).encode()
    require(record["source_sha256"] and all(re.fullmatch("[0-9a-f]{64}", v)
            for v in record["source_sha256"].values()), "invalid source manifest")
    cpus = timing["cpus"]
    require(type(cpus) is int and cpus == record["stages"]["resources"]["workers"] > 0
            and row["elapsed_s"] == timing["seconds"] > 0
            and row["cpu_s"] == timing["cpu_seconds"] and row["threads_per_worker"] == 1
            and row["fit_s"] == record["stages"]["fit"]["seconds"]
            and row["refine_s"] == record["stages"]["refine"]["seconds"], "inconsistent timing")
    metrics = numeric_fields(row, MEASUREMENTS)
    metrics.update(cpus=cpus, cpu_pct=100 * row["cpu_s"] / (cpus * row["elapsed_s"]))
    if "ram_metric" in row:
        metrics["ram_metric"] = row["ram_metric"]
    if method != "cpu":
        gpu = timing["gpu"]
        require(gpu == gpu_summary(directory.with_suffix(".gpu.csv"))
                and row["gpu_model"] == gpu["model"] and row["gpu_avg_pct"] == gpu["mean_pct"]
                and row["gpu_peak_pct"] == gpu["peak_pct"] and row["peak_vram_mib"] == gpu["peak_memory_mib"]
                and type(gpu["samples"]) is int and gpu["samples"] > 0, "inconsistent GPU samples")
        metrics.update(gpu_model=row["gpu_model"], gpu_samples=gpu["samples"])
    return {**ids, "commit": row["commit"], "source_dirty": row["source_dirty"],
            "source_manifest_sha256": hashlib.sha256(sources).hexdigest(), "resources": metrics}


def _check_effective_settings(directory, record, summary, *, expected_fitter=None):
    """Compare the recorded recipe with the policy and both actual solver stages."""
    recipe = record["recipe"]
    policy = read_json(FROZEN_POLICY)
    require(recipe["selection"] == policy and summary["policy_sha256"] == digest(FROZEN_POLICY),
            "wrong selection policy")
    if expected_fitter is not None:
        require(recipe["fitter"] == expected_fitter, "wrong study fitter")
    fields = ("components", "review", "candidate_limit", "fit_split", "pixel_split")
    options = {k: v for k, v in recipe["fitter"].items() if k not in fields}
    metadata = {}
    for phase, stage in zip(PHASES, ("fit", "refine"), strict=True):
        meta = metadata[phase] = read_json(directory / phase / "metadata.json")
        require(record["stages"][stage]["classes"] == summary[phase]["class_counts"]["final"],
                "inconsistent run labels")
        for config in (meta, meta["run_config"]):
            require(all(config[k] == recipe["fitter"][k] for k in fields)
                    and config["backend_options"] == options and config["review_calibration_sha256"] is None,
                    "fitter configuration changed")
        if phase == "refined":
            config = meta["refinement_config"]
            require(config["policy"] == policy and config["backend_options"] == meta["backend_options"]
                    and config["scope"] == "all"
                    and config["absolute_tolerance"] == config["relative_tolerance"] == 1e-8,
                    "refinement settings changed")
    return metadata


def _check_settings(directory, record, old, result, summary):
    require(record["input"] == old["input"], "input differs from historical block")
    require(record["recipe"]["selection"] == old["recipe"]["selection"]
            and summary["policy_sha256"] == old["artifacts"]["policy.json"], "historical policy changed")
    metadata = _check_effective_settings(directory, record, summary, expected_fitter=old["recipe"]["fitter"])
    for phase, meta in metadata.items():
        result["resources"][phase] = numeric_fields(meta["resources"], STAGE_METRICS)
    unavailable = {p: sum(group["unavailable"] for group in summary[p]["families"].values()) for p in PHASES}
    result.update(policy_sha256=summary["policy_sha256"], unavailable=unavailable,
                  trials=summary["refined"]["refinement"]["families"])
    execution = metadata["initial"].get("execution", {})
    return record["versions"], {key: execution.get(key) for key in ("numpy", "scipy", "torch", "cuda")}


def _decisions(before, after):
    labels, scores, _ = before
    new_labels, new_scores, _ = after
    score_changes = {}
    for metric, groups in scores.items():
        a, b = groups["selected"], new_scores[metric]["selected"]
        score_changes[metric] = int(np.count_nonzero((a != b) & ~(np.isnan(a) & np.isnan(b))))
    return {
        "candidates": len(labels["final"]),
        "unclassified": sum(int(np.count_nonzero(v == 0)) for d in (labels, new_labels) for v in d.values()),
        "changed": {k: int(np.count_nonzero(v != new_labels[k])) for k, v in labels.items()},
        "binary_changed": int(np.count_nonzero((labels["final"] > 1) != (new_labels["final"] > 1))),
        "selected_scores_changed": score_changes,
    }


def _pair(roots, camera, method, reference, prepared, history):
    paths = {arm: root / camera / method for arm, root in roots.items()}
    errors = []
    archives = {}
    result = {"errors": errors, "archives": archives}
    try:
        old = _historical(history, camera, method)
    except CHECK_ERRORS:
        old = None
        errors.append("historical_receipt")
    for name, path in ARCHIVES.items():
        try:
            historical = old["artifacts"][path] if old else None
            archives[name] = _archive(paths["before"], paths["after"], path, historical)
            if not archives[name]["exact"]:
                errors.append(name + "_drift")
            for arm in ARMS:
                if historical is not None and archives[name]["sha256"][arm] != historical:
                    errors.append(f"{arm}_{name}_historical")
        except CHECK_ERRORS:
            errors.append(name + "_invalid")
    pairs, versions = {}, {}
    for arm, directory in paths.items():
        try:
            record = read_json(directory / "run.json")
            result[arm] = _measurements(directory, record, camera, method)
        except CHECK_ERRORS:
            errors.append(arm + "_receipt")
            continue
        if prepared is None or old is None:
            errors.append(arm + "_reference")
            continue
        try:
            summary, paired = summarize_run(directory, method, camera, reference / "prepared" / camera, prepared)
            require(summary["status"] == "verified", "run reconstruction failed")
            require(all(record["artifacts"][path] == archives[key]["sha256"][arm]
                        for key, path in ARCHIVES.items()), "archive changed during verification")
            versions[arm] = _check_settings(directory, record, old, result[arm], summary)
            pairs[arm] = paired
            if any(result[arm]["unavailable"].values()):
                errors.append(arm + "_unavailable")
        except CHECK_ERRORS:
            errors.append(arm + "_invalid")
    if len(pairs) == 2:
        if versions["before"] != versions["after"]:
            errors.append("environment_versions")
        if result["before"]["resources"]["cpus"] != result["after"]["resources"]["cpus"]:
            errors.append("cpu_grant")
        for phase in PHASES:
            stats = result[phase] = _decisions(pairs["before"][phase], pairs["after"][phase])
            if (stats["unclassified"] or any(stats["changed"].values())
                    or any(stats["selected_scores_changed"].values())):
                errors.append(phase + "_decisions_or_scores")
        if result["before"]["trials"] != result["after"]["trials"]:
            errors.append("trial_outcomes")
    return result


def verify(before, after, reference, *, history=None, experiment_id=None, commits=None):
    """Read both arms, pairing only the same camera and implementation."""
    roots = {"before": before.resolve(), "after": after.resolve()}
    history = history or HISTORY
    report = {"schema": 1, "cameras": {}, "errors": []}
    pairs = []
    for camera in BLOCKS:
        try:
            prepared, info = _prepared(reference, camera)
        except CHECK_ERRORS:
            prepared, info = None, None
            report["errors"].append(camera + "_reference")
        runs = {}
        report["cameras"][camera] = {"prepared": info, "methods": runs}
        for method in METHODS:
            runs[method] = _pair(roots, camera, method, reference, prepared, history)
            pairs.append(runs[method])
    runs = [p[arm] for p in pairs for arm in ARMS if arm in p]
    revisions = {arm: sorted({p[arm]["commit"] for p in pairs if arm in p}) for arm in ARMS}
    report["revisions"] = revisions
    if (any(len(values) != 1 for values in revisions.values())
            or revisions["before"] == revisions["after"]
            or (commits is not None and any(revisions[arm] != [sha] for arm, sha in zip(ARMS, commits, strict=True)))):
        report["errors"].append("execution_revision")
    experiments = {r["experiment_id"] for r in runs}
    if experiment_id is not None:
        experiments.add(experiment_id)
    run_ids = {r["run_id"] for r in runs}
    if (len(experiments) != 1 or len(run_ids) != 2 * len(pairs)
            or run_ids & (experiments | {r["job_id"] for r in runs})):
        report["errors"].append("run_identity")
    archives = [archive for p in pairs for archive in p["archives"].values()]
    report.update(
        expected_pairs=len(pairs), verified_pairs=sum(not p["errors"] for p in pairs),
        expected_archives=len(pairs) * len(ARCHIVES), exact_archives=sum(a["exact"] for a in archives),
        historical_matches={arm: sum(a["sha256"][arm] == a["sha256"]["historical"] for a in archives)
                            for arm in ARMS},
        passed=not report["errors"] and all(not p["errors"] for p in pairs),
    )
    return report


def main(argv=None):
    parser = JobParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commits", nargs=2, metavar=("BEFORE_SHA", "AFTER_SHA"), required=True)
    args = parser.parse_args(argv)
    config = Config.load()
    config.require_allocation(scheduled=True)
    args.output = config.result_path(args.output)
    with track("verify", "Include both arms and independent score and trial reconstruction.",
               config=config, cpus=allocation(), workers=0, threads_per_worker=1, images_read=0,
               workload="Paired FEL solver archives") as row:
        require_submitted_revision(row)
        if args.output.exists():
            raise FileExistsError("Choose a fresh comparison report")
        report = verify(args.before, args.after, args.reference,
                        experiment_id=row["experiment_id"], commits=args.commits)
        report.update(public_ids(row), commit=row["commit"], source_dirty=row["source_dirty"])
        args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(args.output, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
            json.dump(report, stream, sort_keys=True, allow_nan=False, indent=2)
            stream.write("\n")
        link(config, row["run_id"], "comparison", args.output)
        for role in (*ARMS, "reference"):
            link(config, row["run_id"], role, getattr(args, role))
        print("Exact archive pairs", report["exact_archives"], "of", report["expected_archives"],
              "historical matches", report["historical_matches"], flush=True)
        if not report["passed"]:
            row.update(end_reason="verification-failed", exit_code=1)
            raise ValueError("Verification failed")
        row.update(exit_code=0, blocks=len(BLOCKS), frames=sum(v[0] for v in BLOCKS.values()),
                   pixels=len(BLOCKS) * 256**2, candidates=sum(v[2] for v in BLOCKS.values()))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"FEL verification failed ({type(error).__name__})")
