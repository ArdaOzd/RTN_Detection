"""Pilot two nested 5G-to-3G starts on a bounded development subset."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .common_fit import build_case, holdout_sse, predict, score_fit
from .compare import _review_fit, padded_histograms
from .compare_data import digest, read_json, save_json, save_npz
from .cpu_fit import fit_cpu
from .science import _read_archive, _read_fit


RANDOM_SEED = 912733
PROJECTION_MARGIN = 0.01
FRACTION_UNEXPLAINED = 0.35
BATCH_SIZE = 64


def _case(hist, screen, baseline, options, selection):
    ids = baseline["candidate_index"][selection]
    coords = baseline["coords"][selection]
    medians = screen["centered_median"][coords[:, 0], coords[:, 1]]
    count_key = {"all": "counts", "train": "train_counts"}[options["fit_split"]]
    counts, x, mask, test = padded_histograms(hist, ids, count_key)
    original = build_case(counts, x, mask, medians, options["sensor"], 3)
    pairs = baseline["g5_params"][selection]
    starts = np.stack((pairs[:, [0, 1, 4, 5, 7]], pairs[:, [2, 3, 4, 6, 7]]), axis=1)
    starts = np.clip(starts, original.lower[:, None, :], original.upper[:, None, :])
    return replace(original, starts=starts), test


def _start_costs(case):
    residual = (predict(case.x[:, None], case.starts, 3) - case.y[:, None]) * case.weights[:, None]
    return (residual ** 2).sum(axis=-1)


def _fit(case, options):
    backend = options["backend"]
    settings = options["backend_options"]
    if backend == "cpu":
        return fit_cpu(case, max_nfev=settings.get("max_nfev", 400))

    import torch

    from .gpu_fit import DEFAULT_DTYPE, DEFAULT_MAX_STEPS, DEFAULT_PATIENCE, DEFAULT_STOP_REL, LEARNING_RATES, _device_result

    params, status, nfev, start_index, total, attempted, converged = _device_result(
        case, backend, getattr(torch, settings.get("dtype", DEFAULT_DTYPE)), torch.device(settings.get("device", "cuda")),
        settings.get("max_steps", DEFAULT_MAX_STEPS), settings.get("patience", DEFAULT_PATIENCE),
        settings.get("stop_rel", DEFAULT_STOP_REL), None, settings.get("learning_rate") or LEARNING_RATES[backend], torch,
    )
    return score_fit(case, params, status=status, converged=status > 0, nfev=nfev, start_index=start_index,
                     total_nfev=total, starts_attempted=attempted, starts_converged=converged)


def _splits(indices, size=BATCH_SIZE):
    return np.array_split(indices, max(1, (len(indices) + size - 1) // size))


def pilot(prepared, baseline_path, output, max_rows):
    begin = perf_counter()
    baseline, options = _read_fit(prepared, baseline_path)
    if options["components"] != 5:
        raise ValueError("The nested-start pilot requires baseline 1G, 3G and 5G fits")
    source = read_json(prepared / "metadata.json")
    for kind in ("screen.npz", "hist.npz"):
        if digest(prepared / kind) != source["artifact_sha256"][kind]:
            raise ValueError("The prepared archive no longer matches its saved digest")
    hist = _read_archive(prepared, "hist.npz")
    screen = _read_archive(prepared, "screen.npz")
    ids = baseline["candidate_index"]
    if not np.array_equal(baseline["coords"], screen["coords"][ids]) or not np.array_equal(baseline["split"], screen["split"][ids]):
        raise ValueError("Baseline candidate rows do not match the saved preparation")

    one, three, five = (baseline[f"g{g}_weighted_sse"] for g in (1, 3, 5))
    penalties = (baseline["g3_bic"] - three) - (baseline["g1_bic"] - one)
    gain = one - five
    finite_development = (baseline["split"] == 0) & np.isfinite(one) & np.isfinite(three) & np.isfinite(five)
    candidates = np.flatnonzero(finite_development)
    if not len(candidates):
        raise ValueError("No development rows have usable baseline fits for all three families")
    unexplained = finite_development & (gain > 0) & (gain >= penalties) & (three - five >= FRACTION_UNEXPLAINED * gain)
    projected = np.full((len(ids), 2), np.nan)
    for batch in _splits(candidates, 256):
        case, _ = _case(hist, screen, baseline, options, batch)
        projected[batch] = _start_costs(case)
    projection_better = np.any(projected < three[:, None] * (1 - PROJECTION_MARGIN), axis=1)
    trigger = projection_better.astype(np.uint8) + 2 * unexplained.astype(np.uint8)

    rng = np.random.default_rng(RANDOM_SEED)
    targets = np.flatnonzero(trigger)
    comparison = candidates[trigger[candidates] == 0]
    comparison_size = min(16, len(comparison), max_rows // 8)
    rows = np.r_[rng.choice(targets, size=min(max_rows - comparison_size, len(targets)), replace=False),
                 rng.choice(comparison, size=comparison_size, replace=False)]
    rows.sort()
    if not len(rows):
        raise ValueError("The development pilot selected no trial rows")

    stage_begin = perf_counter()
    output_batches = []
    for batch in _splits(rows):
        case, test = _case(hist, screen, baseline, options, batch)
        fitted = _fit(case, options)
        if options["fit_split"] == "train":
            fitted["heldout_weighted_sse"], fitted["heldout_unweighted_sse"] = holdout_sse(test, case.x, case.mask, fitted["params"], 3)
        limits = options.get("review_limits", {}).get("3")
        _review_fit(fitted, 3, np.ones(len(batch), dtype=bool), limits)
        output_batches.append(fitted)
    elapsed = perf_counter() - stage_begin
    fitted = {key: np.concatenate([batch[key] for batch in output_batches]) for key in output_batches[0]}

    new_score = fitted["weighted_sse"]
    accepted = new_score < three[rows] - np.maximum(1e-8, three[rows] * 1e-8)
    review_mask = {"none": 0, "identifiable": 3, "paper": 15}[options["review"]]
    new_review = accepted & ((fitted["review_flags"] & review_mask) == 0)
    scores = np.column_stack([
        np.where(baseline[f"g{family}_review_pass"][rows], baseline[f"g{family}_bic"][rows], np.inf)
        for family in (1, 3, 5)
    ])
    new_bic = new_score + (baseline["g3_bic"][rows] - three[rows])
    scores[:, 1] = np.where(new_review, np.minimum(new_bic, scores[:, 1]), scores[:, 1])
    before = baseline["final_class"][rows]
    after = np.array([1, 3, 5])[scores.argmin(axis=1)]
    after[~np.isfinite(scores.min(axis=1))] = 0

    output.mkdir(parents=True, exist_ok=True)
    archive = output / "trial.npz"
    save_npz(archive, {
        "candidate_index": ids[rows], "coords": baseline["coords"][rows], "trigger": trigger[rows],
        "projected_sse": projected[rows], "old_weighted_sse": three[rows], "old_final": before,
        "new_final": after, "accepted_weighted_improvement": accepted, "eligible_for_reviewed_choice": new_review,
        **{f"trial_g3_{key}": values for key, values in fitted.items()},
    })
    summary = {
        "sensor": options["sensor"], "backend": options["backend"], "baseline_metadata_sha256": digest(baseline_path / "metadata.json"),
        "prepared_metadata_sha256": digest(prepared / "metadata.json"), "trial_sha256": digest(archive),
        "trial_code_sha256": digest(Path(__file__)), "fit_frame_split": options["fit_split"], "baseline_options": options["backend_options"],
        "development_eligible": len(candidates), "development_triggered": len(targets), "tested_rows": len(rows),
        "triggers": {
            "1": "projected start improves weighted 3G objective by more than 1 percent",
            "2": "5G gain pays the 1G-to-3G penalty and 3G leaves at least 35 percent unexplained",
            "3": "both trigger conditions", "0": "sampled outside the trigger conditions",
        },
        "metrics_by_trigger": {
            str(kind): {"eligible": int(np.count_nonzero(trigger[candidates] == kind)), "tested": int(mask.sum()),
                        "weighted_improved": int(np.count_nonzero(mask & accepted)),
                        "weighted_improved_over_one_percent": int(np.count_nonzero(mask & (new_score < three[rows] * (1 - PROJECTION_MARGIN)))),
                        "final_family_changed": int(np.count_nonzero(mask & (after != before)))}
            for kind in range(4) for mask in [trigger[rows] == kind]
        },
        "final_family_changes": {f"{scalar}_to_{destination}": int(np.count_nonzero((before == scalar) & (after == destination)))
                                 for scalar in sorted(set(before.tolist())) for destination in sorted(set(after.tolist())) if scalar != destination},
        "trial_solver_status_counts": {str(int(key)): int(value) for key, value in
                                       zip(*np.unique(fitted["status"], return_counts=True), strict=True)},
        "total_extra_nfev": int(fitted["total_nfev"].sum()), "polish_wall_seconds": elapsed,
        "pilot_wall_seconds": perf_counter() - begin,
    }
    save_json(output / "metadata.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=256)
    args = parser.parse_args()
    if args.max_rows < 8:
        parser.error("The development pilot requires at least eight trial slots")
    result = pilot(args.prepared, args.baseline, args.out, args.max_rows)
    print(f"{result['sensor']} {result['backend']} pilot completed on {result['tested_rows']} development candidates")


if __name__ == "__main__":
    main()
