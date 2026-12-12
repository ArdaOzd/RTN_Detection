"""Reproduce the scores and summarize each completed solver benchmark cohort."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .compare_data import save_json
from .science import _binary_metrics, _parameter_accuracy
from .verify_results import (
    PARAMETER_COUNT,
    VerificationError,
    read_arrays,
    read_metadata,
    require,
    resolve_reference,
    same,
    sha256,
    verify_family,
    verify_refinement,
)


CAMERAS = ("c4", "c5")
METHODS = ("cpu", "adam", "fused", "trf", "lm", "varpro")
FAMILIES = tuple(PARAMETER_COUNT)
LABELS = (0, *FAMILIES)
DECISIONS = {"initial": "unweighted_sse", "bic": "bic", "final": "bic"}
REVIEW_MASKS = {"none": 0, "identifiable": 3, "paper": 15}
BASELINES = {"cpu": "cpu", "adam": "gpu_codes"}
REFERENCE_DIRS = {"full": "fits/r1", "heldout": "fits/holdout-r1", "controls": "controls/r1"}
REFINED_REFERENCE_DIRS = {"full": "fits/r2", "heldout": "fits/holdout-r2", "controls": "controls/r2"}
FROZEN_POLICY = Path(__file__).with_name("refinement_policy_v2.json")
ARTIFACT_ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, EOFError, BadZipFile)


@dataclass
class Prepared:
    metadata: dict
    metadata_sha256: str
    screen: dict
    hist: dict


def load_prepared(directory, camera):
    metadata = read_metadata(directory)
    require(metadata["sensor"] == camera, "prepared sensor differs from the cohort")
    for name in ("screen.npz", "hist.npz"):
        require(sha256(directory / name) == metadata["artifact_sha256"][name], f"prepared {name} digest mismatch")
    screen = read_arrays(directory / "screen.npz")
    hist = read_arrays(directory / "hist.npz")
    coords = np.argwhere(screen["candidate_mask"])
    require(metadata["candidate_count"] == len(coords), "prepared candidate count mismatch")
    same(screen["coords"], coords, "prepared candidate coordinates differ from the screen")
    same(screen["sensor_coords"], coords + metadata["origin"], "prepared camera-native coordinates differ")
    split = screen["split"]
    require(split.shape == (len(coords),) and np.isin(split, (0, 1)).all(), "invalid prepared pixel split")
    require(metadata["bin_width_adu"] == 1, "unexpected prepared bin width")
    offsets = hist["offsets"]
    require(offsets.shape == (len(coords) + 1,) and offsets.dtype.kind in "iu" and offsets[0] == 0
            and np.all(offsets[1:] > offsets[:-1]), "invalid prepared histogram offsets")
    require(hist["left_center"].shape == (len(coords),) and np.isfinite(hist["left_center"]).all(),
            "invalid prepared bin centers")
    for key in ("counts", "train_counts", "test_counts"):
        counts = hist[key]
        require(counts.shape == (offsets[-1],) and counts.dtype.kind in "iu" and (counts >= 0).all(),
                f"invalid prepared {key}")
    same(hist["counts"], hist["train_counts"] + hist["test_counts"], "prepared frame splits do not sum to all counts")
    frame_test = screen["frame_test_mask"]
    frame_count = metadata["frame_count"]
    require(frame_test.shape == (frame_count,) and frame_test.dtype.kind == "b"
            and 0 < frame_test.sum() < frame_count, "invalid prepared frame split")
    if len(coords):
        for key, count in (("counts", frame_count), ("test_counts", int(frame_test.sum()))):
            totals = np.add.reduceat(hist[key], offsets[:-1], dtype=np.int64)
            require(np.all(totals == count), f"prepared {key} totals do not match the frame split")
    return Prepared(metadata, sha256(directory / "metadata.json"), screen, hist)


def class_counts(labels):
    return {str(label): int(np.count_nonzero(labels == label)) for label in LABELS}


def contingency(expected, predicted):
    return {str(label): class_counts(predicted[expected == label]) for label in LABELS}


def verify_decisions(fit, metadata):
    mask = REVIEW_MASKS[metadata["review"]]
    for family in FAMILIES:
        prefix = f"g{family}_"
        fitted = np.isfinite(fit[prefix + "weighted_sse"])
        flags = fit[prefix + "review_flags"]
        require(flags.shape == fitted.shape and flags.dtype.kind in "iu" and np.isin(flags, range(32)).all(),
                f"invalid {family}G review flags")
        for bit, expected in (
            (1, fitted & ~fit[prefix + "covariance_valid"]),
            (2, fit[prefix + "coincident_shifts"]),
            (16, ~fitted),
        ):
            same((flags & bit) != 0, expected, f"{family}G review flag {bit} disagrees with diagnostics")
        allowed = fitted & ((flags & mask) == 0) if family > 1 else fitted
        same(fit[prefix + "review_pass"], allowed, f"{family}G review pass disagrees with the policy")

    decisions = {}
    counts = {}
    families = np.asarray(FAMILIES)
    for name, score_key in DECISIONS.items():
        scores = np.column_stack([fit[f"g{k}_{score_key}"] for k in FAMILIES])
        allowed = np.isfinite(scores)
        if name == "final":
            allowed &= np.column_stack([fit[f"g{k}_review_pass"] for k in FAMILIES])
        expected = families[np.argmin(np.where(allowed, scores, np.inf), axis=1)]
        expected[~allowed.any(axis=1)] = 0
        actual = fit[f"{name}_class"]
        same(actual, expected, f"{name} family decisions disagree with reconstructed selection")
        decisions[name] = actual
        counts[name] = class_counts(actual)
        require(counts[name] == metadata["class_counts"][name], f"{name} class counts differ from metadata")
    return decisions, counts


def verify_identity(metadata, camera, cohort, prepared, backend):
    require(metadata["sensor"] == camera, "fit sensor differs from the cohort")
    require(metadata["backend"] == metadata["run_config"]["backend"] == backend,
            "fit backend differs from the designated method")
    require(metadata["prepared_metadata_sha256"] == prepared.metadata_sha256,
            "fit was not made from the frozen prepared input")
    fit_split, pixel_split = ("train", "heldout") if cohort == "heldout" else ("all", "all")
    require((metadata["fit_split"], metadata["pixel_split"]) == (fit_split, pixel_split), "unexpected cohort split")
    require(metadata.get("candidate_limit") is None, "benchmark fit used a candidate cap")
    same(metadata["fit_families"], FAMILIES, "fit did not include all three model families")
    return fit_split, pixel_split


def verify_run(directory, camera, cohort, prepared, *, backend, refined):
    metadata = read_metadata(directory)
    if refined:
        require(metadata.get("refinement_round") == 2, "fit did not complete round-two refinement")
    else:
        require("baseline_fits_sha256" not in metadata and "refinement_round" not in metadata,
                "fit includes post-baseline refinement")
    fit_split, pixel_split = verify_identity(metadata, camera, cohort, prepared, backend)
    archive = directory / "fits.npz"
    require(sha256(archive) == metadata["fits_sha256"], "fit archive digest mismatch")
    fit = read_arrays(archive)
    same([k for k in FAMILIES if f"g{k}_params" in fit], FAMILIES, "fit archive is missing a model family")
    expected = (np.flatnonzero(prepared.screen["split"] == 1) if pixel_split == "heldout"
                else np.arange(len(prepared.screen["coords"])))
    index = fit["candidate_index"]
    require(index.dtype.kind in "iu", "candidate index must be integral")
    same(index, expected, "candidate order or coverage differs from the frozen cohort")
    require(metadata["candidate_count"] == len(index), "candidate count differs from metadata")
    for key in ("coords", "sensor_coords", "split"):
        same(fit[key], prepared.screen[key][index], f"fit archive changed canonical {key}")

    families = {}
    for k in FAMILIES:
        require(np.isfinite(fit[f"g{k}_weighted_sse"]).all(), f"benchmark has unavailable {k}G fits")
        families[str(k)] = verify_family(fit, k, fit_split, prepared.hist, index)
    decisions, counts = verify_decisions(fit, metadata)
    return metadata, fit, decisions, counts, families, scores_by_family(fit, fit_split, decisions["final"])


def scores_by_family(fit, fit_split, final):
    fields = ("weighted_sse", "unweighted_sse")
    if fit_split == "train":
        fields += ("heldout_weighted_sse", "heldout_unweighted_sse")
    scores = {}
    for key in fields:
        family_scores = {str(k): fit[f"g{k}_{key}"] for k in FAMILIES}
        selected = np.full(len(final), np.nan)
        for label, values in family_scores.items():
            subset = final == int(label)
            selected[subset] = values[subset]
        scores[key] = {"selected": selected, **family_scores}
    return scores


def score_summary(scores):
    finite = scores[np.isfinite(scores)]
    return {"count": len(finite), "sum": float(finite.sum()) if len(finite) else None,
            "median": float(np.median(finite)) if len(finite) else None}


def score_comparison(current, previous):
    current_finite, previous_finite = np.isfinite(current), np.isfinite(previous)
    common = current_finite & previous_finite
    result = {"matched_finite": int(common.sum()), "current_only": int((current_finite & ~previous_finite).sum()),
              "reference_only": int((previous_finite & ~current_finite).sum())}
    if not common.any():
        return result
    current, previous = current[common], previous[common]
    diff = current - previous
    margin = 0.01 * previous
    previous_sum = float(previous.sum())
    current_sum = float(current.sum())
    result.update(current_sum=current_sum, reference_sum=previous_sum, difference=float(diff.sum()),
                  percent_change=100 * (current_sum - previous_sum) / previous_sum if previous_sum else None,
                  wins_at_one_percent=int((diff < -margin).sum()), losses_at_one_percent=int((diff > margin).sum()))
    return result


def compare_runs(current, previous):
    current_labels, current_scores, split = current
    previous_labels, previous_scores, old_split = previous
    same(split, old_split, "paired comparison used different pixel splits")
    decisions = {}
    for name, labels in current_labels.items():
        old = previous_labels[name]
        same_label = labels == old
        decisions[name] = {
            "agreement": int(same_label.sum()),
            "count": len(labels),
            "by_pixel_split": {
                key: {"agreement": int((same_label & subset).sum()), "count": int(subset.sum())}
                for key, subset in (("development", split == 0), ("heldout", split == 1))
            },
            "reference_to_current": contingency(old, labels),
        }
    scores = {
        key: {family: score_comparison(values, previous_scores[key][family]) for family, values in groups.items()}
        for key, groups in current_scores.items()
    }
    return {"decisions": decisions, "scores": scores}


def trial_counts(directory, policy, verified):
    with np.load(directory / "trials.npz", allow_pickle=False) as archive:
        for family, stats in verified.items():
            strategies = {}
            for kind, enabled in policy["families"].get(family, {}).items():
                if not enabled:
                    continue
                prefix = f"g{family}_{kind}_"
                attempted = len(archive[prefix + "rows"])
                scanned = len(archive.get(prefix + "scan_rows", ()))
                counts = {"attempted": attempted, "scanned": scanned, "extra_nfev": 0}
                if attempted:
                    counts["extra_nfev"] = int(archive[prefix + "total_nfev"].sum())
                    for field in ("trigger_flags", "status"):
                        values, frequencies = np.unique(archive[prefix + field], return_counts=True)
                        counts[f"{field}_counts"] = {
                            str(int(key)): int(value) for key, value in zip(values, frequencies, strict=True)
                        }
                strategies[kind] = counts
            stats["strategies"] = strategies
    return verified


def refinement_summary(directory, metadata, fit, paired, camera, cohort, prepared, frozen, expected_baseline):
    policy_sha, policy = frozen
    config = metadata["refinement_config"]
    require(config["policy_sha256"] == metadata["refinement_policy_sha256"] == policy_sha and
            config["policy"] == policy, "refinement differs from the frozen policy")
    require(metadata["refinement_scope"] == "all" and config["max_rows"] is None,
            "refinement did not cover the whole cohort")
    baseline = resolve_reference(directory, metadata["baseline"])
    require(expected_baseline is None or baseline.resolve() == expected_baseline.resolve(),
            "refinement baseline pointer differs from the matching round-one record")
    require((baseline / "metadata.json").is_file() and (baseline / "fits.npz").is_file(),
            "round-one baseline archives are missing at the recorded location")
    baseline_meta = read_metadata(baseline)
    require("refinement_round" not in baseline_meta and "baseline_fits_sha256" not in baseline_meta,
            "refinement baseline record is not a first-round fit")
    verify_identity(baseline_meta, camera, cohort, prepared, metadata["backend"])
    require(baseline_meta["fits_sha256"] == metadata["baseline_fits_sha256"],
            "baseline fit digest differs from its completion record")
    require((directory / "trials.npz").is_file(), "completed refinement metadata exists without a trial archive")
    verified = verify_refinement(directory, metadata, fit, FAMILIES, prepared.hist)
    with np.load(baseline / "fits.npz", allow_pickle=False) as original:
        prior_labels = {name: original[f"{name}_class"] for name in DECISIONS}
        prior_scores = scores_by_family(original, metadata["fit_split"], prior_labels["final"])
        for family in FAMILIES:
            require(np.isfinite(prior_scores["weighted_sse"][str(family)]).all(),
                    f"refinement baseline has unavailable {family}G fits")
        previous = (prior_labels, prior_scores, original["split"])
    comparison = compare_runs(paired, previous)
    transition = comparison["decisions"]["final"]["reference_to_current"]
    transitions = {f"{start}_to_{end}": count for start, row in transition.items() for end, count in row.items() if count}
    require(transitions == metadata["r1_to_r2_final_classes"], "refinement class transitions differ from metadata")
    return {
        "scope": metadata["refinement_scope"],
        "candidate_count": metadata["refinement_candidate_count"],
        "policy_sha256": policy_sha,
        "trials_sha256": metadata["trials_sha256"],
        "families": trial_counts(directory, policy, verified),
        "comparison_to_baseline": comparison,
    }


def control_metrics(fit, prepared, truth):
    metadata, screen = prepared.metadata, prepared.screen
    require(str(truth["sensor"]) == metadata["sensor"], "control truth sensor differs from preparation")
    if "raw_sha256" in truth:
        require(str(truth["raw_sha256"]) == metadata["raw_sha256"], "control truth differs from prepared raw stack")
    screened = screen["ad_mask"].ravel()
    target, is_rtn, scenario = (truth[key] for key in ("exact_order_target", "is_rtn", "scenario"))
    require(target.shape == is_rtn.shape == scenario.shape == screened.shape, "control truth and tile dimensions differ")
    require(np.isin(target, LABELS).all() and is_rtn.dtype.kind == "b", "invalid control truth labels")
    flat = np.ravel_multi_index(fit["coords"].T, screen["ad_mask"].shape)
    same(np.sort(flat), np.arange(len(target)), "control fit does not cover every truth pixel")
    predicted = np.zeros(len(target), dtype=int)
    predicted[flat] = fit["final_class"]
    scored = target != 0
    exact = scored & (target == predicted)
    forced_rtn = predicted > 1
    detected_rtn = forced_rtn & screened
    return {
        "count": len(target),
        "exact_family_scored": int(scored.sum()),
        "exact_family_recovered": int(exact.sum()),
        "truth_to_final": contingency(target, predicted),
        "rtn_after_screen": _binary_metrics(is_rtn, detected_rtn),
        "rtn_if_screen_bypassed": _binary_metrics(is_rtn, forced_rtn),
        "parameter_recovery_when_correct_order": _parameter_accuracy(truth, fit, flat, predicted),
        "scenarios": {
            str(key): {"count": int(subset.sum()), "final_classes": class_counts(predicted[subset]),
                       "rtn_after_screen": _binary_metrics(is_rtn[subset], detected_rtn[subset])}
            for key in np.unique(scenario) for subset in [scenario == key]
        },
    }


def error_message(error):
    # Report validation reasons without exposing absolute storage paths or metadata values.
    if isinstance(error, VerificationError):
        return str(error)
    return type(error).__name__


def summarize_run(directory, camera, cohort, prepared, truth, backend, *, frozen=None, expected_baseline=None):
    if not (directory / "metadata.json").is_file():
        return {"status": "missing", "artifact": "metadata.json"}, None
    if not (directory / "fits.npz").is_file():
        return {"status": "invalid", "anomaly": "completed metadata exists without a fit archive"}, None
    try:
        metadata, fit, decisions, counts, families, scores = verify_run(
            directory, camera, cohort, prepared, backend=backend, refined=frozen is not None,
        )
        paired = (decisions, scores, fit["split"])
        result = {
            "status": "verified",
            "backend": metadata["backend"],
            "candidate_count": metadata["candidate_count"],
            "fit_split": metadata["fit_split"],
            "pixel_split": metadata["pixel_split"],
            "review": metadata["review"],
            "fits_sha256": metadata["fits_sha256"],
            "class_counts": counts,
            "families": families,
            "scores": {key: {family: score_summary(values) for family, values in groups.items()}
                       for key, groups in scores.items()},
        }
        resources = metadata.get("resources", {})
        result["resources"] = {key: resources[key] for key in (
            "wall_seconds", "cpu_seconds", "cpu_affinity_count", "own_high_water_rss_bytes",
            "child_high_water_rss_bytes", "process_tree_peak_rss_bytes", "process_tree_peak_pss_bytes", "cuda_allocator",
        ) if key in resources}
        if truth is not None:
            result["controls"] = control_metrics(fit, prepared, truth)
        if frozen is not None:
            result["refinement"] = refinement_summary(
                directory, metadata, fit, paired, camera, cohort, prepared, frozen, expected_baseline,
            )
            result["cumulative_resources"] = metadata["cumulative_resources"]
    except ARTIFACT_ERRORS as error:
        return {"status": "invalid", "anomaly": error_message(error)}, None
    return result, paired


def summarize(study, reference, *, refined=False):
    prepared_data = lru_cache(maxsize=2)(load_prepared)
    frozen = (sha256(FROZEN_POLICY), json.loads(FROZEN_POLICY.read_text())) if refined else None
    reference_dirs = REFINED_REFERENCE_DIRS if refined else REFERENCE_DIRS
    summary = {"schema_version": 1, "round": 2 if refined else 1, "cameras": {}, "missing": [], "anomalies": []}
    for camera in CAMERAS:
        camera_results = {}
        summary["cameras"][camera] = camera_results
        for cohort, base_dir in reference_dirs.items():
            comparison = {"runs": {}, "references": {}, "comparisons": {}}
            camera_results[cohort] = comparison
            reference_dir = reference / base_dir / camera
            prior_dir = reference / REFERENCE_DIRS[cohort] / camera
            prepared_dir = prior_dir / "prepared" if cohort == "controls" else reference / "prepared" / camera
            try:
                prepared = prepared_data(prepared_dir, camera)
                comparison["prepared_metadata_sha256"] = prepared.metadata_sha256
                truth = read_arrays(prior_dir / "input" / "truth.npz") if cohort == "controls" else None
            except ARTIFACT_ERRORS as error:
                status = "missing" if isinstance(error, FileNotFoundError) else "invalid"
                comparison["inputs"] = {"status": status, "reason": error_message(error)}
                summary["missing" if status == "missing" else "anomalies"].append(f"{camera}/{cohort}/inputs")
                continue
            reference_rows = {}
            for name, backend in BASELINES.items():
                result, rows = summarize_run(
                    reference_dir / backend, camera, cohort, prepared, truth, backend,
                    frozen=frozen, expected_baseline=prior_dir / backend,
                )
                comparison["references"][name] = result
                if rows is not None:
                    reference_rows[name] = rows
            for method in METHODS:
                result, rows = summarize_run(
                    study / camera / method / cohort, camera, cohort, prepared, truth, method, frozen=frozen,
                )
                comparison["runs"][method] = result
                if rows is not None:
                    comparison["comparisons"][method] = {
                        name: compare_runs(rows, previous) for name, previous in reference_rows.items()
                    }
            for group in ("runs", "references"):
                for name, result in comparison[group].items():
                    if result["status"] in {"missing", "invalid"}:
                        kind = "missing" if result["status"] == "missing" else "anomalies"
                        summary[kind].append(f"{camera}/{cohort}/{group}/{name}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=Path("NEW_CODES/results"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--refined", action="store_true", help="verify round-two fits, their baseline, and archived trials")
    args = parser.parse_args()
    summary = summarize(args.study, args.reference, refined=args.refined)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_json(args.output, summary)
    print(json.dumps({key: len(summary[key]) for key in ("missing", "anomalies")}))
    return int(bool(summary["anomalies"]))


if __name__ == "__main__":
    raise SystemExit(main())
