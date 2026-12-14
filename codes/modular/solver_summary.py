"""Combine independently checked study outputs, external process timers and GPU samples."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .compare_data import digest, read_json, save_json
from .solver_metrics import CAMERAS, METHODS


def paired_interval(coords, current, previous):
    """Percent change in selected held-out error, resampling 16x16 spatial tiles."""
    if (len(current) != len(previous) or not np.isfinite(current).all()
            or not np.isfinite(previous).all() or np.sum(previous) <= 0):
        raise ValueError("Invalid paired held-out cohort")
    if np.any((coords < 0) | (coords >= 256)):
        raise ValueError("Expected local paper-tile coordinates")
    blocks = (coords[:, 0].astype(int) // 16) * 16 + coords[:, 1] // 16
    totals = np.bincount(blocks, previous, minlength=256)
    deltas = np.bincount(blocks, current - previous, minlength=256)
    rng = np.random.default_rng(20261212)
    draws = rng.integers(0, 256, size=(5000, 256))
    denominators = totals[draws].sum(axis=1)
    if np.any(denominators == 0):
        raise ValueError("A resample had no held-out error")
    percent = 100 * deltas[draws].sum(axis=1) / denominators
    return [float(v) for v in np.percentile(percent, [2.5, 97.5])]


def selected_errors(folder):
    with np.load(folder / "fits.npz", allow_pickle=False) as fit:
        labels = fit["final_class"]
        error = np.full(len(labels), np.nan)
        for family in (1, 3, 5):
            match = labels == family
            error[match] = fit[f"g{family}_heldout_weighted_sse"][match]
        return fit["coords"], error


def measure(folder):
    t = read_json(folder / "process-time.json")
    meta = read_json(folder / "metadata.json")
    if t["exit_code"] or t["wall_seconds"] <= 0 or digest(folder / "fits.npz") != meta["fits_sha256"]:
        raise ValueError("Missing or incomplete timed run")
    cpus = meta["resources"]["cpu_affinity_count"]
    share = 100 * (t["user_seconds"] + t["system_seconds"]) / (cpus * t["wall_seconds"])
    gpu = folder / "nvidia-smi.csv"
    result = {
        "seconds": t["wall_seconds"], "host_cpus": cpus, "cpu_pct": share,
        "peak_pss_mib": (meta["resources"]["process_tree_peak_pss_bytes"] or 0) / 2**20,
        "gpu_pct": None, "gpu_peak_pct": None, "gpu_peak_mib": None, "gpu_samples": 0,
    }
    if gpu.exists():
        with gpu.open(newline="") as stream:
            samples = list(csv.DictReader(stream, skipinitialspace=True))
        active = [float(row["utilization.gpu [%]"]) for row in samples]
        devices = {row["name"].strip() for row in samples}
        if len(devices) != 1 or "" in devices or not all(0 <= v <= 100 for v in active):
            raise ValueError("Bad GPU samples")
        result.update(gpu_pct=float(np.mean(active)), gpu_peak_pct=max(active), gpu_samples=len(active),
                      gpu_peak_mib=max(float(row["memory.used [MiB]"]) for row in samples))
    elif meta["backend"] != "cpu":
        raise ValueError("Missing GPU telemetry")
    return result


def compare_full(directory, cpu):
    with np.load(directory / "fits.npz", allow_pickle=False) as a, np.load(cpu / "fits.npz", allow_pickle=False) as b:
        if not np.array_equal(a["sensor_coords"], b["sensor_coords"]):
            raise ValueError("Unpaired coordinates")
        current, previous = a["final_class"], b["final_class"]
        changed = np.flatnonzero(current != previous)
        result = {
            "label_changes": int(len(changed)),
            "binary_changes": int(((current > 1) != (previous > 1)).sum()),
            "family_sse": {},
        }
        for g in (1, 3, 5):
            x, y = a[f"g{g}_weighted_sse"], b[f"g{g}_weighted_sse"]
            delta = x - y
            result["family_sse"][str(g)] = {
                "max_abs_delta": float(np.max(np.abs(delta))),
                "better_by_1pct": int(np.count_nonzero(delta < -0.01 * y)),
                "worse_by_1pct": int(np.count_nonzero(delta > 0.01 * y)),
                "median_winning_nfev": float(np.median(a[f"g{g}_nfev"])),
                "converged": int(a[f"g{g}_converged"].sum()),
                "rank_deficient": int((~a[f"g{g}_covariance_valid"]).sum()),
            }
        if directory.parent.name == "trf":
            result["trf_differences"] = [{
                "sensor_coords": a["sensor_coords"][i].tolist(),
                **{name: {"label": int(fit["final_class"][i]),
                          "bic3": float(fit["g3_bic"][i]), "bic5": float(fit["g5_bic"][i]),
                          "pass5": bool(fit["g5_review_pass"][i])}
                   for name, fit in (("cpu", b), ("trf", a))},
            } for i in changed]
        return result


def summarize(root, reference):
    records, details = [], {}
    for number, stage in enumerate(("study", "refined"), start=1):
        audit = read_json(root / "checks" / f"{stage}.json")
        if audit["anomalies"] or audit["missing"] or audit["round"] != number:
            raise ValueError("A complete independent verification is required")
        for camera in CAMERAS:
            data = audit["cameras"][camera]
            cpu = root / stage / camera / "cpu"
            coords, baseline = selected_errors(cpu / "heldout")
            details[camera, number] = {}
            for method in METHODS:
                folder = root / stage / camera / method
                for cohort in ("full", "heldout", "controls"):
                    run = data[cohort]["runs"][method]
                    if run["status"] != "verified" or digest(folder / cohort / "fits.npz") != run["fits_sha256"]:
                        raise ValueError("Fit has changed since verification")
                    if stage == "refined" and digest(folder / cohort / "trials.npz") != run["refinement"]["trials_sha256"]:
                        raise ValueError("Trials have changed since verification")
                fit = data["full"]["runs"][method]
                controls = data["controls"]["runs"][method]["controls"]
                counts = fit["class_counts"]["final"]
                current_coords, errors = selected_errors(folder / "heldout")
                if not np.array_equal(current_coords, coords):
                    raise ValueError("Held-out coordinates differ")
                lo, hi = paired_interval(coords, errors, baseline)
                info = compare_full(folder / "full", cpu / "full")
                timing = measure(folder / "full")
                base = root / "study" / camera / method / "full"
                execution = read_json(base / "metadata.json")["execution"]
                total = timing["seconds"] + (measure(base)["seconds"] if number == 2 else 0)
                det = controls["rtn_after_screen"]
                details[camera, number][method] = {**info, "execution_r1": execution}
                records.append({
                    "camera": camera, "round": number, "method": method, **timing,
                    "total_seconds": round(total, 3), "n": fit["candidate_count"],
                    "g1": counts["1"], "g3": counts["3"], "g5": counts["5"],
                    "label_changes": info["label_changes"], "binary_changes": info["binary_changes"],
                    "heldout_n": len(errors), "heldout_sse": float(errors.sum()),
                    "delta_pct": float(100 * (errors.sum() / baseline.sum() - 1)),
                    "lower_pct": lo, "upper_pct": hi,
                    "exact_family": controls["exact_family_recovered"], "family_n": controls["exact_family_scored"],
                    **{k: det[k] for k in ("tp", "fp", "tn", "fn")},
                })
    previous = {}
    for camera in CAMERAS:
        previous[camera] = {}
        for backend in ("cpu", "gpu_codes"):
            previous[camera][backend] = {
                stage: measure(reference / "fits" / stage / camera / backend) for stage in ("r1", "r2")
            }
    return {"runs": records, "previous": previous,
            "details": {f"{camera}_r{number}": value for (camera, number), value in details.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.root, args.reference)
    save_json(args.root / "summary.json", summary)
    with (args.root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary["runs"][0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary["runs"])


if __name__ == "__main__":
    main()
