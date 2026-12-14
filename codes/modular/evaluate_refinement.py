"""Score paired held-out runs after a refinement policy has been frozen."""

import argparse
from pathlib import Path

import numpy as np

from .compare_data import digest, read_json, save_json
from .science import _fit_comparison, _ratio, _read_archive, _read_fit


def _fit_health(baseline, refined, family):
    status = {}
    for label, fit in (("baseline", baseline), ("refined", refined)):
        prefix = f"g{family}_"
        status[label] = {
            "nonconverged": int(np.count_nonzero(~fit[prefix + "converged"])),
            "invalid_covariance": int(np.count_nonzero(~fit[prefix + "covariance_valid"])),
            "coincident_shifts": int(np.count_nonzero(fit[prefix + "coincident_shifts"])),
            "any_active_bound": int(np.count_nonzero(np.any(fit[prefix + "active_bounds"], axis=1))),
        }
    return status


def evaluate(prepared, baseline_dir, refined_dir, policy):
    policy_digest = digest(policy)
    refined_info = read_json(refined_dir / "metadata.json")
    if refined_info.get("refinement_policy_sha256") != policy_digest:
        raise ValueError("Refinement output must match the frozen policy before evaluation")
    for name in ("metadata", "fits"):
        extension = {"metadata": "json", "fits": "npz"}[name]
        if refined_info.get(f"baseline_{name}_sha256") != digest(baseline_dir / f"{name}.{extension}"):
            raise ValueError("Refinement output must point to the exact baseline archive")
    baseline, baseline_info = _read_fit(prepared, baseline_dir)
    refined, refined_info = _read_fit(prepared, refined_dir)
    if any(info["fit_split"] != "train" or info["pixel_split"] != "heldout"
           for info in (baseline_info, refined_info)):
        raise ValueError("Evaluation requires held-out pixels fitted only to training-frame counts")
    if baseline_info["backend"] != refined_info["backend"]:
        raise ValueError("Refinement evaluation requires the same fit backend")

    source = read_json(prepared / "metadata.json")
    if digest(prepared / "screen.npz") != source["artifact_sha256"]["screen.npz"]:
        raise ValueError("The prepared screen no longer matches the recorded digest")
    screen = _read_archive(prepared, "screen.npz")
    expected = np.flatnonzero(screen["split"] == 1)
    if refined_info.get("refinement_scope") not in {"all", "heldout"} or refined_info.get("refinement_candidate_count") != len(expected):
        raise ValueError("Refinement must consider the complete held-out pixel set")
    for fit in (baseline, refined):
        ids = fit["candidate_index"]
        if not np.array_equal(np.sort(ids), expected) or not np.array_equal(fit["coords"], screen["coords"][ids]):
            raise ValueError("Both fits must cover exactly the complete held-out pixel set")
    if "r2_triggered" not in refined:
        raise ValueError("Refinement evaluation requires corresponding trigger flags")

    comparison = _fit_comparison(baseline, refined)
    overall = comparison["final_family_heldout_weighted_sse"]
    cohort = comparison["refinement_cohorts"]["second_triggered"]
    triggered = cohort["final_family_heldout_weighted_sse"]
    return {
        "sensor": source["sensor"], "backend": baseline_info["backend"],
        "refinement_policy_sha256": policy_digest, "heldout_candidate_count": len(expected),
        "comparison": comparison,
        "fit_health": {str(family): _fit_health(baseline, refined, family) for family in (3, 5)},
        "predictive_checks": {
            "overall_paired_coverage": _ratio(overall["pairs"], len(expected)),
            "triggered_paired_coverage": _ratio(triggered["pairs"], cohort["common_candidates"]),
            "overall_selected_family_loss_did_not_increase": (
                overall["second_sum"] <= overall["first_sum"] if overall["pairs"] else None
            ),
            "triggered_selected_family_loss_decreased": (
                triggered["second_sum"] < triggered["first_sum"] if triggered["pairs"] else None
            ),
            "triggered_more_wins_than_losses_at_one_percent_margin": (
                triggered["second_lower_by_margin"] > triggered["first_lower_by_margin"] if triggered["pairs"] else None
            ),
        },
        "scope": "Predictive accuracy is conditional on common clipping, AD screening and the histogram grid built from all frames. It does not provide physical-state ground truth.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "baseline", "refined", "policy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.prepared, args.baseline, args.refined, args.policy)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, result)


if __name__ == "__main__":
    main()
