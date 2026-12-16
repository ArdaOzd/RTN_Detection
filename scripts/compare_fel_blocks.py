"""Verify and compare FEL analyzer runs on the two frozen paper blocks."""

import argparse
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from codes.modular.compare_data import PAPER_TILES, digest, read_json, save_json
from codes.modular.run_logger import RunLogger
from rtn.processing import public_ids
from codes.modular.solver_metrics import (
    ARTIFACT_ERRORS, CAMERAS, FAMILIES, METHODS, compare_runs, error_message,
    load_prepared, score_summary, scores_by_family, verify_decisions, verify_identity,
)
from codes.modular.verify_results import read_arrays, read_metadata, require, same, verify_family, verify_refinement


BLOCK_SHAPE = (256, 256)
RUN_STAGES = ("resources", "reuse_prepared", "fit", "refine")
PHASES = ("initial", "refined")
INPUT_KEYS = (
    "sensor", "shape", "origin", "raw_sha256", "ordered_frame_manifest_sha256",
    "source_metadata_sha256", "artifact_sha256",
)
PREPARED_ARCHIVES = ("screen.npz", "hist.npz", "all_hist.npz")
STAGE_METRICS = ("wall_seconds", "cpu_seconds") + tuple(
    f"{scope}_{name}"
    for scope in ("process_tree", "root_process")
    for name in ("sample_count", "sample_interval_seconds", "peak_rss_bytes", "peak_pss_bytes",
                 "mean_pss_bytes", "pss_sampled_seconds", "peak_processes", "peak_threads")
)
RESOURCE_FIELDS = (
    *STAGE_METRICS, "cpu_affinity_count", "own_high_water_rss_bytes", "child_high_water_rss_bytes",
)
RESOURCE_STAGES = (
    "load_shared_inputs", "fit_g1", "fit_g3", "fit_g5", "worker_accounting", "cpu_worker_accounting",
    "g3_residual", "g3_nested", "g5_residual", "g5_nested", "review_and_select", "write_artifacts",
)


def numeric_fields(data, keys):
    return {key: data[key] for key in keys if key in data
            and (data[key] is None or (type(data[key]) in (int, float) and np.isfinite(data[key])))}


def digest_fields(data, keys):
    return {key: data[key] for key in keys if re.fullmatch(r"[a-f0-9]{64}", str(data.get(key)))}


def resources(metadata):
    measured = metadata["resources"]
    cuda = measured["cuda_allocator"]
    allocator = None
    if cuda is not None:
        allocator = numeric_fields(cuda, ("max_allocated_bytes", "max_reserved_bytes"))
        if re.fullmatch(r"[\w .()+-]{1,80}", cuda["device"], flags=re.ASCII):
            allocator["device"] = cuda["device"]
    return {
        **numeric_fields(measured, RESOURCE_FIELDS),
        "cuda_allocator": allocator,
        "stages": {name: numeric_fields(measured["stages"][name], RESOURCE_FIELDS)
                   for name in RESOURCE_STAGES if name in measured["stages"]},
    }


def load_reference(directory, camera):
    prepared = load_prepared(directory, camera)
    meta = prepared.metadata
    frames, origin = PAPER_TILES[camera]
    require(meta["shape"] == [frames, *BLOCK_SHAPE] and meta["frame_count"] == frames
            and meta["origin"] == list(origin) and prepared.screen["candidate_mask"].shape == BLOCK_SHAPE,
            "frozen preparation is outside the expected paper block")
    hashes = digest_fields(meta["artifact_sha256"], PREPARED_ARCHIVES)
    require(set(hashes) == set(PREPARED_ARCHIVES), "frozen preparation has an incomplete digest inventory")
    identity = digest_fields(meta, INPUT_KEYS[3:-1])
    require("raw_sha256" in identity and "ordered_frame_manifest_sha256" in identity,
            "frozen preparation lacks raw stack or ordered frame provenance")
    all_hist = directory / "all_hist.npz"
    require(digest(all_hist) == hashes[all_hist.name], "frozen all-pixel histogram digest mismatch")
    summary = {
        "status": "verified",
        "shape": meta["shape"],
        "origin": meta["origin"],
        "frame_count": frames,
        "pixel_count": int(np.prod(BLOCK_SHAPE)),
        "candidate_count": meta["candidate_count"],
        "development_candidates": int(np.count_nonzero(prepared.screen["split"] == 0)),
        "heldout_pixel_candidates": int(np.count_nonzero(prepared.screen["split"] == 1)),
        "prepared_metadata_sha256": prepared.metadata_sha256,
        "artifact_sha256": hashes,
        "verified_artifacts": list(PREPARED_ARCHIVES),
        **identity,
    }
    return prepared, summary


def stage_summary(directory, method, camera, prepared, record, *, phase):
    path = directory / phase
    meta = read_metadata(path)
    fit_split, _ = verify_identity(meta, camera, "full", prepared, method)
    require(meta["fits_sha256"] == record["artifacts"][f"{phase}/fits.npz"], "fit digest differs from run record")
    fit = read_arrays(path / "fits.npz")
    index = fit["candidate_index"]
    require(index.dtype.kind in "iu", "candidate index must be integral")
    same(index, np.arange(prepared.metadata["candidate_count"]), "candidate order or coverage differs from frozen block")
    require(meta["candidate_count"] == len(index), "candidate count differs from fit metadata")
    for key in ("coords", "sensor_coords", "split"):
        same(fit[key], prepared.screen[key], f"fit archive changed canonical {key}")

    families = {}
    for family in FAMILIES:
        verified = verify_family(fit, family, fit_split, prepared.hist, index)
        status = fit[f"g{family}_status"]
        statuses, counts = np.unique(status, return_counts=True)
        families[str(family)] = {
            **verified, "status_counts": {str(int(code)): int(count) for code, count in zip(statuses, counts, strict=True)},
            "budget_exhausted": int(np.count_nonzero(status == 0)),
            "negative_status": int(np.count_nonzero(status < 0)),
            "total_nfev": int(fit[f"g{family}_total_nfev"].sum()),
        }
    decisions, counts = verify_decisions(fit, meta)
    selected = decisions["final"]
    scores = scores_by_family(fit, fit_split, selected)
    reduced = {str(family): fit[f"g{family}_reduced_chi2"] for family in FAMILIES}
    chosen_chi2 = np.full(len(index), np.nan)
    for family in FAMILIES:
        chosen = selected == family
        chosen_chi2[chosen] = reduced[str(family)][chosen]
    scores["reduced_chi2"] = {"selected": chosen_chi2, **reduced}
    result = {
        "candidate_count": len(index),
        "candidate_order_verified": True,
        "class_counts": counts,
        "families": families,
        "scores": {name: {group: score_summary(values) for group, values in groups.items()}
                   for name, groups in scores.items()},
        "resources": resources(meta),
        **numeric_fields(meta, ("workers", "batch_size")),
        "fits_sha256": meta["fits_sha256"],
    }
    if phase == "refined":
        config = meta["refinement_config"]
        require(meta["refinement_round"] == 2 and meta["refinement_scope"] == "all" and config["max_rows"] is None,
                "refinement did not cover the full benchmark block")
        require(meta["baseline"] in (None, "../initial"), "refinement baseline differs from the initial stage")
        require(meta["refinement_policy_sha256"] == config["policy_sha256"] == record["artifacts"]["policy.json"],
                "refinement policy differs from the run record")
        require(meta["trials_sha256"] == record["artifacts"]["refined/trials.npz"],
                "refinement trials digest differs from the run record")
        result["refinement"] = {
            "candidate_count": meta["refinement_candidate_count"],
            "trials_sha256": meta["trials_sha256"],
            "families": verify_refinement(path, {**meta, "baseline": "../initial"}, fit, FAMILIES, prepared.hist),
        }
    else:
        require("refinement_round" not in meta, "initial stage contains refinement output")
        execution = meta.get("execution", {})
        result["execution"] = {
            **numeric_fields(execution, ("worker_budget", "pool_size", "batches_per_family", "padding_fraction")),
            "families": {str(k): numeric_fields(execution.get("families", {}).get(str(k), {}), (
                "solver_wall_seconds", "total_nfev", "prediction_evaluations", "dense_prediction_evaluations",
            )) for k in FAMILIES},
        }
    return result, (decisions, scores, fit["split"])


def summarize_run(directory, method, camera, prepared_dir, prepared):
    run_path = directory / "run.json"
    if not run_path.is_file():
        return {"status": "missing"}, {}
    result = {}
    try:
        record = read_json(run_path)
        status = record["status"]
        require(status in ("complete", "running", "failed"), "unexpected run status")
        result.update(
            status=status,
            **public_ids(record),
            **numeric_fields(record, ("wall_seconds",)),
            stages={name: {"status": record["stages"][name]["status"],
                           **numeric_fields(record["stages"][name], ("seconds",))}
                    for name in RUN_STAGES if name in record["stages"]
                    and record["stages"][name]["status"] in ("complete", "running", "failed", "skipped")},
        )
        if status != "complete":
            error = record.get("error_type")
            if isinstance(error, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,80}", error):
                result["error_type"] = error
            return result, {}
        require(prepared is not None, "frozen preparation is unavailable or invalid")
        record = RunLogger.verify(directory, prepared=prepared_dir)
        recipe = record["recipe"]
        require(recipe["sensor"] == camera and recipe["method"] == method and recipe["reuse_prepared"] is True,
                "run recipe does not match the requested prepared block or method")
        require(recipe["fitter"]["candidate_limit"] is None, "run recipe has a candidate cap")
        actual_input = {key: prepared.metadata.get(key) for key in INPUT_KEYS}
        actual_input["prepared_metadata_sha256"] = prepared.metadata_sha256
        require(record["input"] == actual_input, "run inputs differ from the frozen preparation")
        require(all(result["stages"][name]["status"] == "complete" for name in RUN_STAGES[:-1]),
                "run has incomplete initial stages")
        count = prepared.metadata["candidate_count"]
        require(record["stages"]["fit"]["candidates"] == record["stages"]["reuse_prepared"]["candidates"] == count,
                "run record reports incomplete candidate coverage")
        plan = record["stages"]["resources"]
        device = "cpu" if method == "cpu" else "cuda"
        require(plan["device"] == device, "run execution device differs from the requested method")
        result.update(prepared_verified=True, policy_sha256=record["artifacts"]["policy.json"],
                      resource_plan={"device": device, **numeric_fields(plan, ("workers", "batch_size", "refine_batch_size"))})
        paired = {}
        result["initial"], paired["initial"] = stage_summary(directory, method, camera, prepared, record, phase="initial")
        require(result["stages"]["refine"]["status"] == ("complete" if count else "skipped"),
                "run did not complete expected refinement")
        result["refined"] = None
        if count:
            result["refined"], paired["refined"] = stage_summary(directory, method, camera, prepared, record, phase="refined")
        result["status"] = "verified"
        return result, paired
    except ARTIFACT_ERRORS as error:
        result.update(status="invalid", error=error_message(error))
        return result, {}


def compare_to_cpu(current, cpu):
    report = compare_runs(current, cpu)
    for name, decisions in report["decisions"].items():
        labels, expected = current[0][name], cpu[0][name]
        both_classified = (labels != 0) & (expected != 0)
        gained = both_classified & (expected == 1) & (labels > 1)
        lost = both_classified & (expected > 1) & (labels == 1)
        decisions.update(
            family_changes=int(np.count_nonzero(labels != expected)),
            binary_compared=int(both_classified.sum()),
            binary_changes=int(gained.sum() + lost.sum()),
            single_to_multi=int(gained.sum()),
            multi_to_single=int(lost.sum()),
            unavailable_pairs=int((~both_classified).sum()),
        )
    return report


def summarize(root, reference):
    cameras = {}
    for camera in CAMERAS:
        prepared_dir = reference / "prepared" / camera
        prepared = None
        try:
            prepared, frozen = load_reference(prepared_dir, camera)
        except ARTIFACT_ERRORS as error:
            frozen = {"status": "invalid" if prepared_dir.is_dir() else "missing", "error": error_message(error)}
        runs, comparisons = {}, {}
        for method in METHODS:
            runs[method], comparisons[method] = summarize_run(root / camera / method, method, camera, prepared_dir, prepared)
        cpu = runs["cpu"]
        for method, row in runs.items():
            if row["status"] != "verified":
                continue
            if cpu["status"] != "verified":
                row["vs_cpu"] = {"status": "cpu_unavailable"}
            elif cpu["policy_sha256"] != row["policy_sha256"]:
                row["vs_cpu"] = {"status": "different_selection_policy"}
            else:
                row["vs_cpu"] = {"status": "compared", **{
                    phase: compare_to_cpu(comparisons[method][phase], comparisons["cpu"][phase])
                    for phase in PHASES if phase in comparisons[method]
                }}
                if cpu.get("wall_seconds") and row.get("wall_seconds"):
                    row["vs_cpu"]["wall_speedup"] = cpu["wall_seconds"] / row["wall_seconds"]
        cameras[camera] = {"prepared": frozen, "runs": runs}
    return {"schema": 1, "cameras": cameras}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with camera and method subdirectories")
    parser.add_argument("--reference", type=Path, required=True, help="directory containing prepared/CAMERA")
    parser.add_argument("--output", type=Path, required=True, help="output JSON file")
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, summarize(args.root, args.reference))


if __name__ == "__main__":
    main()
