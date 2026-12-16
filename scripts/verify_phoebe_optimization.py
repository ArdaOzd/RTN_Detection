"""Reconstruct selected Phoebe runs and compare their archives with retained full-block outputs.

Use public labels. Pass absolute paths to real directories, including the prepared
directory itself for each --screen. Historical SHA-256 values are measured here.
"""

from dataclasses import asdict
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
from codes.modular.compare_data import read_json
from codes.modular.solver_metrics import FAMILIES
from codes.modular.solver_study import METHODS as STUDY_FITTERS
from codes.modular.verify_results import require
from rtn.processing import LEDGER, public_ids, read, validate_row
from rtn.tracking import link, require_submitted_revision, track
from scripts.analysis_integrity import _path, compare
from scripts.benchmark_blocks import BLOCKS, METHODS
from scripts.compare_fel_blocks import PHASES, PREPARED_ARCHIVES, load_reference, numeric_fields, summarize_run
from scripts.verify_fel_optimization import (
    ARCHIVES, CHECK_ERRORS, MEASUREMENTS, _archive_drift, _check_effective_settings,
)


STUDY_MANIFEST = LEDGER.parent / "singular/solver-study-20261212/manifest.json"
SCREEN_FIELDS = {"ad", "ad_mask", "candidate_mask", "coords", "sensor_coords", "split", "frame_test_mask",
                 "valid_trace", "clipped_sample_count", "left_center", "offsets", "counts", "train_counts",
                 "test_counts"}
PREPARATION = ("sensor", "shape", "origin", "frame_count", "candidate_count", "raw_sha256",
               "ordered_frame_manifest_sha256", "source_metadata_sha256", "dither_seed", "pixel_split_seed",
               "ad_threshold", "clip_scale")
# The old-code replay reproduced the current CPU trials. Limit the historical
# exception to the six fields and per-camera maxima reported in
# results/modular/phoebe-optimization-20261215/{README.md,verify.json}.
CPU_SEED_FIELDS = {
    "g3_nested_scan_seed_weighted_sse", "g3_nested_seed_weighted_sse",
    "g3_residual_scan_seed_weighted_sse", "g3_residual_seed_weighted_sse",
    "g5_residual_scan_seed_weighted_sse", "g5_residual_seed_weighted_sse",
}
CPU_SEED_ATOL = {"c4": 1.71e-13, "c5": 1.82e-12}


def _archive(old, new):
    diff = compare(old, new)
    arrays = diff["arrays"]
    require(arrays, "Empty archive")
    drift = _archive_drift(arrays, screen_fields=SCREEN_FIELDS)
    return dict(sha256={name: diff[source]["files"][old.name]["sha256"]
                       for name, source in (("historical", "before"), ("current", "after"))},
                arrays=len(arrays), changed_arrays=len(drift), drift=drift,
                mismatches=sum(item.get("mismatches", 0) for item in drift),
                incomparable_arrays=sum("mismatches" not in item for item in drift),
                exact=diff["identical"], bitwise_equal=diff["bitwise_equal"],
                numerical_equal=diff["numerical_equal"])


def _matches_history(archive, camera, phase, method=None):
    """Keep bitwise differences visible and bound permitted numerical drift."""
    if phase == "screen.npz":
        fields, atol = {"ad"}, 8 * np.spacing(float(BLOCKS[camera][0]))
    elif phase == "trials" and method == "cpu" and camera in CPU_SEED_ATOL:
        fields, atol = CPU_SEED_FIELDS, CPU_SEED_ATOL[camera]
    else:
        return archive["numerical_equal"]
    for diff in archive["drift"]:
        if diff["status"] == "bits":
            continue
        delta = diff.get("max_abs_diff")
        if not (diff["status"] == "changed" and diff["field"] in fields
                and diff["nonfinite_mismatches"] == 0
                and isinstance(delta, (int, float)) and 0 <= delta <= atol):
            return False
    return True


def _delta(left, right):
    require(left.shape == right.shape, "Different array shapes")
    changed = (left != right) & ~(np.isnan(left) & np.isnan(right))
    finite = changed & np.isfinite(left) & np.isfinite(right)
    maximum = 0.0
    if finite.any():
        with np.errstate(over="ignore"):
            maximum = float(np.max(np.abs(left[finite].astype(float) - right[finite].astype(float))))
    rows = changed.reshape(len(left), -1).any(axis=1)
    return rows, dict(changed=int(rows.sum()), fraction=float(rows.mean()),
                      nonfinite_mismatches=int(changed.sum() - finite.sum()),
                      max_abs_diff=maximum if np.isfinite(maximum) else "overflow")


def _decisions(old, new):
    with np.load(old, allow_pickle=False) as a, np.load(new, allow_pickle=False) as b:
        x, y = a["final_class"], b["final_class"]
        n = len(x)
        require(n > 0 and x.shape == y.shape == (n,) and
                a["sensor_coords"].shape == b["sensor_coords"].shape == (n, 2), "Invalid fit alignment")
        coords = np.any(a["sensor_coords"] != b["sensor_coords"], axis=1)
        classified = (x != 0) & (y != 0)
        result = dict(candidates=n, sensor_coords_changed=int(coords.sum()),
                      bic_changed=int(np.count_nonzero(a["bic_class"] != b["bic_class"])),
                      family_changed=int((x != y).sum()), unclassified_pairs=int((~classified).sum()),
                      binary_changed=int((classified & ((x > 1) != (y > 1))).sum()))
        if coords.any():
            return result
        for field in ("params", "weighted_sse", "unweighted_sse", "bic"):
            affected = np.zeros(n, dtype=bool)
            groups = {}
            for family in FAMILIES:
                key = f"g{family}_{field}"
                changed, groups[str(family)] = _delta(a[key], b[key])
                affected |= changed
            result[field] = dict(changed=int(affected.sum()), fraction=float(affected.mean()), families=groups)
            if field != "params":
                chosen = [np.choose(np.searchsorted(FAMILIES, labels), [data[f"g{k}_{field}"] for k in FAMILIES])
                          for data, labels in ((a, x), (b, y))]
                for values in chosen:
                    values[~classified] = np.nan
                result[field]["selected"] = _delta(*chosen)[1]
        return result


def _receipt(directory, camera, method, experiment_id):
    row, = read(_path(directory / "processing.jsonl"))
    validate_row(row)
    ids = public_ids(row)
    require("job_id" in ids and (experiment_id is None or ids["experiment_id"] == experiment_id)
            and row["kind"] == "run" and row["site"] == "phoebe" and row["scheduler"] == "slurm"
            and row["status"] == "completed" and row.get("exit_code", 0) == 0
            and row["camera"] == camera and row["method"] == method and row["blocks"] == 1
            and row["frames"] == BLOCKS[camera][0] and row["candidates"] == BLOCKS[camera][2]
            and row["stage"] == ("screen" if method == "dithered-ad" else "fit-refine")
            and len(row["commit"]) == 40 and row["source_dirty"] is False, "Unexpected receipt")
    return dict(ids, commit=row["commit"], source_dirty=row["source_dirty"],
                resources=numeric_fields(row, MEASUREMENTS + ("input_s", "prepare_s", "cpus", "cpu_pct")))


def _historical_path(camera, method, phase):
    root = "study" if phase == "initial" else "refined"
    return Path(root) / camera / method / "full" / Path(ARCHIVES[phase]).name


def _run(directory, archive, reference, prepared, camera, method, experiment_id, artifacts):
    errors, archives = [], {}
    result = dict(errors=errors, archives=archives, reconstruction="invalid")
    for phase, name in ARCHIVES.items():
        historical = _historical_path(camera, method, phase)
        old, new = archive / historical, directory / name
        try:
            item = archives[phase] = _archive(old, new)
            if artifacts is not None and item["sha256"]["historical"] != artifacts[historical.as_posix()]["sha256"]:
                errors.append(phase + "_historical")
            if item["incomparable_arrays"]:
                errors.append(phase + "_fields")
            elif not _matches_history(item, camera, phase, method):
                errors.append(phase + "_drift")
            if phase in PHASES:
                stats = result[phase] = _decisions(old, new)
                if (stats["sensor_coords_changed"] or stats["bic_changed"]
                        or stats["family_changed"] or stats["unclassified_pairs"]):
                    errors.append(phase + "_decisions")
        except CHECK_ERRORS:
            errors.append(phase + "_invalid")
    record = None
    try:
        record = read_json(_path(directory / "run.json"))
        receipt = _receipt(directory, camera, method, experiment_id)
        result.update(receipt)
        require(public_ids(receipt) == public_ids(record) and receipt["commit"] == record["revision"]["commit"]
                and record["revision"]["source_changes"] is False, "Mismatched receipt")
    except CHECK_ERRORS:
        errors.append("receipt")
    try:
        for name in ("run.json", "policy.json", "initial/metadata.json", "refined/metadata.json", *ARCHIVES.values()):
            _path(directory / name)
        summary, _ = summarize_run(directory, method, camera, reference, prepared)
        require(summary["status"] == "verified", "Failed reconstruction")
        result["reconstruction"] = "verified"
        result["policy_sha256"] = summary["policy_sha256"]
        if record is not None:
            try:
                expected = asdict(STUDY_FITTERS[method]()) if artifacts is not None else None
                _check_effective_settings(directory, record, summary, expected_fitter=expected)
            except CHECK_ERRORS:
                errors.append("settings")
        result["unavailable"] = {p: sum(group["unavailable"] for group in summary[p]["families"].values())
                                 for p in PHASES}
        if any(result["unavailable"].values()):
            errors.append("unavailable")
        for key in ARCHIVES:
            measured = (summary["refined"]["refinement"]["trials_sha256"] if key == "trials"
                        else summary[key]["fits_sha256"])
            require(measured == archives[key]["sha256"]["current"], "Archive changed")
    except CHECK_ERRORS:
        errors.append("reconstruction")
    return result


def _screen(directory, reference, prepared, camera, experiment_id):
    errors, archives = [], {}
    result = dict(errors=errors, archives=archives)
    for name in PREPARED_ARCHIVES:
        try:
            item = archives[name] = _archive(reference / name, directory / name)
            if not _matches_history(item, camera, name):
                errors.append(name + "_drift")
        except CHECK_ERRORS:
            errors.append(name + "_invalid")
    try:
        with (np.load(_path(reference / "screen.npz"), allow_pickle=False) as old,
              np.load(_path(directory / "screen.npz"), allow_pickle=False) as new):
            result["equal"] = {key: np.array_equal(old[key], new[key])
                               for key in ("ad_mask", "candidate_mask", "coords", "sensor_coords", "split",
                                           "frame_test_mask")}
        require(all(result["equal"].values()), "Screen decisions changed")
    except CHECK_ERRORS:
        errors.append("screen_decisions")
    try:
        meta = read_json(_path(directory / "metadata.json"))
        require(prepared and all(meta[k] == prepared.metadata[k] for k in PREPARATION)
                and all(meta["artifact_sha256"][k] == archives[k]["sha256"]["current"]
                        and prepared.metadata["artifact_sha256"][k] == archives[k]["sha256"]["historical"]
                        for k in PREPARED_ARCHIVES), "Preparation changed")
        # A standalone diagnostic can compare loose archives. A tracked study
        # needs an independent measurement tying those bytes to a screen run.
        if experiment_id is not None:
            require(not directory.samefile(reference), "Reference used as a measurement")
        if (directory.parent / "processing.jsonl").exists():
            result.update(_receipt(directory.parent, camera, "dithered-ad", experiment_id))
        measured = False
        for filename in ("measurement.json", "screening.json"):
            path = _path(directory.parent / filename)
            if path.exists():
                record = read_json(path)
                ids = public_ids(record)
                require("job_id" in ids and "run_id" in ids
                        and (experiment_id is None or ids["experiment_id"] == experiment_id)
                        and (not public_ids(result) or public_ids(result) == ids)
                        and record.get("sensor", record.get("camera")) == camera
                        and record["raw_sha256"] == meta["raw_sha256"]
                        and record["ordered_frame_manifest_sha256"] == meta["ordered_frame_manifest_sha256"]
                        and record["artifact_sha256"] == meta["artifact_sha256"], "Wrong screening receipt")
                result.update(ids)
                measured = True
        require(measured or experiment_id is None, "Missing screening measurement")
    except CHECK_ERRORS:
        errors.append("preparation")
    return result


def verify(reference, archive, runs=(), screens=(), *, experiment_id=None, manifest=None):
    """Tracked studies pin original archives and defaults. Omit manifest for local diagnostics."""
    require(runs or screens, "Choose at least one block")
    artifacts = read_json(manifest)["artifacts"] if manifest is not None and runs else None
    report = dict(schema=1, references={}, runs=[], screens=[], errors=[])
    prepared = {}
    seen = set()
    for kind, entries in (("runs", runs), ("screens", screens)):
        for label, camera, *methods, folder in entries:
            key = (kind, label, camera, *methods)
            require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,39}", label) and key not in seen
                    and camera in BLOCKS and (not methods or methods[0] in METHODS), "Invalid selection")
            seen.add(key)
            frozen = reference / "prepared" / camera
            if camera not in prepared:
                try:
                    for name in ("metadata.json", *PREPARED_ARCHIVES):
                        _path(frozen / name)
                    block, info = load_reference(frozen, camera)
                    require(info["candidate_count"] == BLOCKS[camera][2], "Wrong reference size")
                    prepared[camera] = block
                    report["references"][camera] = info
                except CHECK_ERRORS:
                    prepared[camera] = None
                    report["errors"].append(camera + "_reference")
            if methods:
                item = _run(Path(folder), archive, frozen, prepared[camera], camera, methods[0], experiment_id, artifacts)
                item["method"] = methods[0]
            else:
                item = _screen(Path(folder), frozen, prepared[camera], camera, experiment_id)
            item.update(label=label, camera=camera)
            item["status"] = ("failed" if item["errors"] else
                              "exact" if all(a["exact"] for a in item["archives"].values()) else
                              "numerically_equal" if all(a["numerical_equal"] for a in item["archives"].values())
                              else "drift")
            report[kind].append(item)
    items = report["runs"] + report["screens"]
    ids = [item["run_id"] for item in items if "run_id" in item]
    if len(set(ids)) != len(ids):
        report["errors"].append("repeated_run_id")
    archives = [a for item in items for a in item["archives"].values()]
    report.update(expected_archives=3 * len(items), exact_archives=sum(a["exact"] for a in archives),
                  numerical_equal_archives=sum(a["numerical_equal"] for a in archives),
                  all_arrays_equal=len(archives) == 3 * len(items) and all(a["bitwise_equal"] for a in archives),
                  passed=not report["errors"] and not any(item["errors"] for item in items))
    return report


def main(argv=None):
    parser = JobParser(description=__doc__)
    for name in ("reference", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run", nargs=4, action="append", default=[], metavar=("LABEL", "CAM", "METHOD", "DIR"))
    parser.add_argument("--screen", nargs=3, action="append", default=[], metavar=("LABEL", "CAM", "DIR"))
    args = parser.parse_args(argv)
    entries = args.run + args.screen
    if not entries or not all(p.is_absolute() for p in (args.reference, args.archive, args.output,
                                                        *(Path(row[-1]) for row in entries))):
        parser.error("Choose blocks and use absolute paths")
    config = Config.load()
    config.require_allocation(scheduled=True)
    args.output = config.result_path(args.output)
    with track("verify", "Include archive comparisons and independent fit and trial reconstruction.",
               config=config, cpus=allocation(), workers=0, threads_per_worker=1, images_read=0,
               workload="Phoebe historical archive verification") as row:
        require_submitted_revision(row)
        if args.output.exists():
            raise FileExistsError("Choose a fresh comparison report")
        report = verify(args.reference, args.archive, args.run, args.screen,
                        experiment_id=row["experiment_id"], manifest=STUDY_MANIFEST)
        report.update(public_ids(row), commit=row["commit"], source_dirty=row["source_dirty"])
        args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(args.output, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
            json.dump(report, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        for role in ("reference", "archive", "comparison"):
            link(config, row["run_id"], role, args.output if role == "comparison" else getattr(args, role))
        for index, entry in enumerate(entries):
            link(config, row["run_id"], "input-" + str(index), entry[-1])
        print("Exact archives", report["exact_archives"], "of", report["expected_archives"],
              "numerically equal", report["numerical_equal_archives"], flush=True)
        row.update(blocks=len(entries), frames=sum(BLOCKS[e[1]][0] for e in entries),
                   pixels=len(entries) * 256**2, candidates=sum(BLOCKS[e[1]][2] for e in entries))
        if not report["passed"]:
            row.update(end_reason="verification-failed", exit_code=1)
            raise ValueError("Verification failed")
        row.update(exit_code=0)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"Phoebe verification failed ({type(error).__name__})")
