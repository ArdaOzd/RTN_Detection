"""Pilot residual-guided side-peak seeds on paired development candidates."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .common_fit import SQRT_2PI, build_case, holdout_sse, predict
from .compare import _review_fit, padded_histograms
from .compare_data import digest, read_json, save_json, save_npz
from .polish_dev import _fit
from .science import _read_archive, _read_fit
from .stage_resources import Resources


RANDOM_SEED = 215970
SEEDS_PER_FAMILY = 2
DEFAULT_ROWS = 256
DEFAULT_BATCH = 128


def _bounded_pair(left, right, residual, ceiling):
    """Solve each two-mass weighted least-squares box exactly."""
    square_left = np.einsum("ij,ij->i", left, left)
    square_right = np.einsum("ij,ij->i", right, right)
    cross = np.einsum("ij,ij->i", left, right)
    target_left = left @ residual
    target_right = right @ residual
    determinant = square_left * square_right - cross**2
    valid = determinant > np.finfo(float).eps * square_left * square_right
    free_left = np.divide(square_right * target_left - cross * target_right, determinant,
                          out=np.zeros_like(determinant), where=valid)
    free_right = np.divide(square_left * target_right - cross * target_left, determinant,
                           out=np.zeros_like(determinant), where=valid)

    def bounded_best(target, square):
        return np.divide(target, square, out=np.zeros_like(square), where=square > 0).clip(0, ceiling)

    low = np.zeros_like(determinant)
    high = np.full_like(determinant, ceiling)
    candidates_left = np.stack((free_left, low, high, bounded_best(target_left, square_left),
                                bounded_best(target_left - cross * ceiling, square_left)), axis=1)
    candidates_right = np.stack((free_right, bounded_best(target_right, square_right),
                                 bounded_best(target_right - cross * ceiling, square_right), low, high), axis=1)
    delta = (square_left[:, None] * candidates_left**2 + square_right[:, None] * candidates_right**2
             + 2 * cross[:, None] * candidates_left * candidates_right
             - 2 * target_left[:, None] * candidates_left - 2 * target_right[:, None] * candidates_right)
    valid &= ((free_left >= 0) & (free_left <= ceiling)
              & (free_right >= 0) & (free_right <= ceiling))
    delta[~valid, 0] = np.inf
    rows = np.arange(len(delta))
    best = delta.argmin(axis=1)
    return candidates_left[rows, best], candidates_right[rows, best], delta[rows, best]


def _seeds(x, target, weights, anchor, family, lower, upper):
    n_side = family - 1
    center, sigma = anchor[-2:] if family == 3 else anchor[[2, 4]]
    shift_index = n_side + (1 if family == 3 else 2)
    shifts = np.arange(lower[shift_index], upper[shift_index] + 1)

    def gaussian(centers):
        return np.exp(-0.5 * ((x - centers) / sigma)**2) / (SQRT_2PI * sigma)

    core = gaussian(center)
    prediction = core.copy()
    if family == 5:
        retained = np.clip(anchor[:2], lower[:2], upper[:2])
        retained_shift = anchor[3]
        prediction += (retained[0] * (gaussian(center - retained_shift) - core)
                       + retained[1] * (gaussian(center + retained_shift) - core))
        shifts = shifts[np.abs(shifts - retained_shift) >= 2]
    left = (gaussian((center - shifts)[:, None]) - core) * weights
    right = (gaussian((center + shifts)[:, None]) - core) * weights
    residual = (target - prediction) * weights
    left_mass, right_mass, delta = _bounded_pair(left, right, residual, upper[0])

    best = int(delta.argmin())
    away = np.abs(shifts - shifts[best]) >= max(2, min(sigma, 5))
    alternate = int(np.where(away, delta, np.inf).argmin()) if np.any(away) else best
    chosen = [best, alternate]
    shift, w_left, w_right = shifts[chosen], left_mass[chosen], right_mass[chosen]
    if family == 3:
        return np.column_stack((w_left, w_right, np.full(2, center), shift, np.full(2, sigma)))
    return np.column_stack((np.broadcast_to(retained, (2, 2)), w_left, w_right,
                            np.full(2, center), np.full(2, retained_shift), shift, np.full(2, sigma)))


def _choose_rows(baseline, hist, limit):
    # Choose the same coordinates for each backend before inspecting any fit.
    dev = np.flatnonzero(baseline["split"] == 0)
    ids = baseline["candidate_index"][dev]
    lengths = np.diff(hist["offsets"])[ids]
    order = dev[np.lexsort((ids, lengths))]
    if len(dev) <= limit:
        return order
    rng = np.random.default_rng(RANDOM_SEED)
    quotas = [len(part) for part in np.array_split(np.arange(limit), 4)]
    return np.concatenate([group[np.sort(rng.choice(len(group), size=quota, replace=False))]
                           for group, quota in zip(np.array_split(order, 4), quotas, strict=True)])


def _family_pass(family, hist, rows, medians, baseline, options, anchors, batch_size):
    count_key = {"all": "counts", "train": "train_counts"}[options["fit_split"]]
    fit_blocks = []
    seed_blocks = []
    for i in range(0, len(rows), batch_size):
        section = slice(i, i + batch_size)
        ids = baseline["candidate_index"][rows[section]]
        counts, x, mask, test = padded_histograms(hist, ids, count_key)
        case = build_case(counts, x, mask, medians[section], options["sensor"], family)
        seed_input = anchors[section]
        eligible = case.eligible & np.all(np.isfinite(seed_input), axis=1)
        starts = case.starts[:, :SEEDS_PER_FAMILY].copy()
        for j in np.flatnonzero(eligible):
            valid = case.mask[j]
            starts[j] = _seeds(case.x[j, valid], case.y[j, valid], case.weights[j, valid],
                               seed_input[j], family, case.lower[j], case.upper[j])
        case = replace(case, starts=starts, eligible=eligible)
        trial = _fit(case, options)
        if options["fit_split"] == "train":
            trial["heldout_weighted_sse"], trial["heldout_unweighted_sse"] = holdout_sse(
                test, x, mask, trial["params"], family
            )
        limits = options.get("review_limits", {}).get(str(family))
        _review_fit(trial, family, np.ones(len(ids), dtype=bool), limits)
        fit_blocks.append(trial)
        residual = (predict(x[:, None], starts, family) - case.y[:, None]) * case.weights[:, None]
        seed_blocks.append(np.where(eligible[:, None], (residual**2).sum(axis=-1), np.nan))
    return ({key: np.concatenate([block[key] for block in fit_blocks]) for key in fit_blocks[0]},
            np.concatenate(seed_blocks))


def pilot(prepared, baseline_path, output, max_rows, batch_size):
    baseline, options = _read_fit(prepared, baseline_path)
    if options["components"] != 5:
        raise ValueError("The residual-seed pilot requires both mixture orders and 1G")
    source = read_json(prepared / "metadata.json")
    for kind in ("screen.npz", "hist.npz"):
        if digest(prepared / kind) != source["artifact_sha256"][kind]:
            raise ValueError("The prepared archive no longer matches its saved digest")
    hist = _read_archive(prepared, "hist.npz")
    screen = _read_archive(prepared, "screen.npz")
    candidates = baseline["candidate_index"]
    if (not np.array_equal(baseline["coords"], screen["coords"][candidates])
            or not np.array_equal(baseline["split"], screen["split"][candidates])):
        raise ValueError("Baseline candidate rows do not match the saved preparation")
    rows = _choose_rows(baseline, hist, max_rows)
    if not len(rows):
        raise ValueError("No development rows are available for the residual-seed pilot")
    coords = baseline["coords"][rows]
    medians = screen["centered_median"][coords[:, 0], coords[:, 1]]
    review_mask = {"none": 0, "identifiable": 3, "paper": 15}[options["review"]]
    scores = np.column_stack([
        np.where(baseline[f"g{family}_review_pass"][rows], baseline[f"g{family}_bic"][rows], np.inf)
        for family in (1, 3, 5)
    ])
    before = baseline["final_class"][rows]
    anchors = baseline["g1_params"][rows]
    summary = {}
    arrays = {"candidate_index": candidates[rows], "coords": coords, "old_final": before}
    with Resources() as usage:
        for index, family in enumerate((3, 5), start=1):
            trial, seed_sse = _family_pass(family, hist, rows, medians, baseline, options, anchors, batch_size)
            usage.mark(f"seed_and_fit_g{family}")
            old_sse = baseline[f"g{family}_weighted_sse"][rows]
            new_sse = trial["weighted_sse"]
            tolerance = np.maximum(1e-8, old_sse * 1e-8)
            lower = np.isfinite(new_sse) & (~np.isfinite(old_sse) | (new_sse < old_sse - tolerance))
            reviewed = lower & ((trial["review_flags"] & review_mask) == 0)
            n_bins = np.diff(hist["offsets"])[candidates[rows]]
            new_bic = new_sse + trial["params"].shape[1] * np.log(n_bins)
            scores[:, index] = np.where(reviewed, np.minimum(new_bic, scores[:, index]), scores[:, index])
            anchors = np.where(lower[:, None], trial["params"], baseline[f"g{family}_params"][rows])
            summary[str(family)] = {
                "seed_sse_improved_over_one_percent": int(np.count_nonzero(np.any(seed_sse < .99 * old_sse[:, None], axis=1))),
                "weighted_improved": int(lower.sum()),
                "weighted_improved_over_one_percent": int(np.count_nonzero(new_sse < .99 * old_sse)),
                "weighted_improved_over_ten_percent": int(np.count_nonzero(new_sse < .90 * old_sse)),
                "eligible_for_reviewed_choice": int(reviewed.sum()),
                "extra_nfev": int(trial["total_nfev"].sum()),
                "status_counts": {str(int(k)): int((trial["status"] == k).sum()) for k in np.unique(trial["status"])},
            }
            arrays.update({f"trial_g{family}_{key}": values for key, values in trial.items()})
            arrays.update({f"g{family}_old_weighted_sse": old_sse, f"g{family}_seed_weighted_sse": seed_sse,
                           f"g{family}_accepted": lower, f"g{family}_admissible": reviewed})

        after = np.array([1, 3, 5])[scores.argmin(axis=1)]
        after[~np.isfinite(scores.min(axis=1))] = 0
        arrays["new_final"] = after
        output.mkdir(parents=True, exist_ok=True)
        archive = output / "trial.npz"
        save_npz(archive, arrays)
        usage.mark("save_trial")
        resources = usage.summary()
    result = {
        "sensor": options["sensor"], "backend": options["backend"], "fit_frame_split": options["fit_split"],
        "baseline_metadata_sha256": digest(baseline_path / "metadata.json"),
        "prepared_metadata_sha256": digest(prepared / "metadata.json"),
        "trial_code_sha256": digest(Path(__file__)), "trial_sha256": digest(archive),
        "baseline_options": options["backend_options"], "tested_rows": len(rows),
        "sampling_seed": RANDOM_SEED, "batch_size": batch_size, "seed_count_per_family": SEEDS_PER_FAMILY,
        "families": summary, "resources": resources,
        "class_changes": {f"{old}_to_{new}": int(((before == old) & (after == new)).sum())
                          for old in np.unique(before) for new in np.unique(after)
                          if old != new and np.any((before == old) & (after == new))},
    }
    save_json(output / "metadata.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    args = parser.parse_args()
    if args.max_rows < 4 or args.batch_size < 1:
        parser.error("Use at least four trial slots and a positive batch size")
    result = pilot(args.prepared, args.baseline, args.out, args.max_rows, args.batch_size)
    print(f"{result['sensor']} {result['backend']} seed pilot tested {result['tested_rows']} development candidates")


if __name__ == "__main__":
    main()
