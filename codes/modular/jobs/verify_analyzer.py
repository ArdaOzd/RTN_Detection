"""Verify paired analyzer runs in an allocation and export path-free performance evidence."""

import argparse
from pathlib import Path

from codes.modular.cluster import Config, allocation
from codes.modular.compare_data import digest, read_json, save_json
from codes.modular.run_logger import RunLogger
from codes.modular.solver_metrics import load_prepared, verify_decisions
from codes.modular.verify_results import read_arrays, require, same, verify_family, verify_refinement
from rtn.processing import public_ids


def check_run(directory, prepared, method, arm):
    timing = read_json(directory / "benchmark.json")
    first = read_json(directory / "initial/metadata.json")
    second = read_json(directory / "refined/metadata.json")
    process = directory.with_suffix(".time").read_text().split()
    require(len(process) == 5 and process[-1] == "0", "incomplete process time record")
    require(first["backend"] == second["backend"] == method, "solver mismatch")
    require(first["prepared_metadata_sha256"] == digest(prepared / "metadata.json"), "input mismatch")
    if arm.startswith("new"):
        RunLogger.verify(directory, prepared=prepared)
    checksums = {}
    for stage, name, key, meta in (
        ("initial", "fits.npz", "fits_sha256", first),
        ("refined", "fits.npz", "fits_sha256", second),
        ("refined", "trials.npz", "trials_sha256", second),
    ):
        value = digest(directory / stage / name)
        require(value == timing[stage][key] == meta[key], "archive changed after timing")
        checksums[f"{stage}/{name}"] = value
    stats = {
        **public_ids(timing),
        "pipeline_s": timing["wall_seconds"], "ingest_screen_s": timing["ingest_screen_seconds"],
        "process_s": float(process[0]), "process_cpu_s": float(process[1]) + float(process[2]),
        "max_rss_kib": int(process[3]), "workers": first["workers"],
        "fit_refine_peak_pss_bytes": max((m["resources"]["process_tree_peak_pss_bytes"] or 0
                                          for m in (first, second))),
    }
    if method == "trf":
        stats["cuda_peak_reserved_bytes"] = max(m["resources"]["cuda_allocator"]["max_reserved_bytes"]
                                                for m in (first, second))
        stats["initial_solver_s"] = sum(row["solver_wall_seconds"]
                                       for row in first["execution"]["families"].values())
    if arm.startswith("new"):
        record = read_json(directory / "run.json")
        stats["outside_stages_s"] = record["wall_seconds"] - sum(row["seconds"]
                                                                 for row in record["stages"].values())
    return checksums, stats


def check_cohort(root, reference, camera, method):
    shared = reference / "prepared" / camera
    common = load_prepared(shared, camera)
    canonical = None
    samples = {}
    for arm in ("old", "new", "new2", "old2"):
        directory = root / arm / method / camera
        prepared = shared if method == "trf" else directory / "prepared"
        if method == "cpu":
            meta = read_json(prepared / "metadata.json")
            for key in ("raw_sha256", "ordered_frame_manifest_sha256", "shape", "origin", "candidate_count"):
                require(meta[key] == common.metadata[key], "input changed")
            for name in ("screen.npz", "hist.npz", "all_hist.npz"):
                require(digest(prepared / name) == meta["artifact_sha256"][name]
                        == common.metadata["artifact_sha256"][name], "screen or histogram changed")
        sums, samples[arm] = check_run(directory, prepared, method, arm)
        if canonical is None:
            canonical = sums
        require(canonical == sums, "paired numerical outputs differ")

    # The four sets are byte-identical. Independently validate the common arrays once.
    directory = root / "new" / method / camera
    for stage in ("initial", "refined"):
        fit = read_arrays(directory / stage / "fits.npz")
        meta = read_json(directory / stage / "metadata.json")
        ids = fit["candidate_index"]
        require(len(ids) == (256 if method == "cpu" else common.metadata["candidate_count"]), "wrong sample size")
        for key in ("coords", "sensor_coords", "split"):
            same(fit[key], common.screen[key][ids], "candidate mapping mismatch")
        for family in (1, 3, 5):
            verify_family(fit, family, "all", common.hist, ids)
        verify_decisions(fit, meta)
    # Older path-free records omit the sibling pointer. Both digests are checked by the verifier.
    trials = verify_refinement(directory / "refined", {**meta, "baseline": "../initial"},
                               fit, (1, 3, 5), common.hist)
    return {
        "camera": camera, "method": method, "frames": common.metadata["frame_count"],
        "candidates": common.metadata["candidate_count"], "fitted": len(ids),
        "raw_sha256": common.metadata["raw_sha256"], "prepared_sha256": common.metadata["artifact_sha256"],
        "matching_output_sha256": canonical, "final_counts": meta["class_counts"]["final"],
        "verified_trials": trials, "runs": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("methods", nargs="+", choices=("cpu", "trf"))
    args = parser.parse_args()
    Config.load().require_allocation(scheduled=True)
    allocation()
    results = [check_cohort(args.measurements, args.reference, camera, method)
               for method in args.methods for camera in ("c4", "c5")]
    save_json(args.output, results)
