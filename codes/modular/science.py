"""Frozen synthetic controls and paired diagnostics for the RTN comparison."""

import argparse
from collections import Counter
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .common_fit import PARAMETER_NAMES
from .compare_data import atomic_file, digest, save_json, save_npz
from .npy import open_frames
from .science_temporal import temporal_evidence


FAMILIES = (1, 3, 5)
CONTROL_SEED = 514209
CONTROL_REPEATS = 12
SENSOR_FRAMES = {"c4": 999, "c5": 10_000}
SENSOR_SIGMA = {"c4": 4.5, "c5": 3.0}


def _allocate_frames(n, weights):
    expected = np.asarray(weights) * (n - len(weights))
    taken = np.floor(expected).astype(int) + 1
    extras = np.argsort(-(expected % 1), kind="stable")[: n - taken.sum()]
    taken[extras] += 1
    return taken


def _state_train(n, weights, visits, rng):
    totals = _allocate_frames(n, weights)
    visits = np.minimum(visits, totals)
    allotments = []
    for total, events in zip(totals, visits, strict=True):
        allotments.append(1 + rng.multinomial(total - events, rng.dirichlet(np.ones(events) * 2)))
    visit_count = max(visits)
    cycles = [[] for _ in range(visit_count)]
    for state, durations in enumerate(allotments):
        for cycle in rng.choice(visit_count, size=len(durations), replace=False):
            cycles[cycle].append(state)
    used = Counter()
    segments = []
    for cycle in cycles:
        for state in rng.permutation(cycle):
            segments.append(np.full(allotments[state][used[state]], state, dtype=np.int8))
            used[state] += 1
    return np.concatenate(segments)


def _generate_controls(sensor):
    n = SENSOR_FRAMES[sensor]
    default_sigma = SENSOR_SIGMA[sensor]
    sensor_id = tuple(SENSOR_FRAMES).index(sensor)
    scenarios = (
        ("quiet", (0,), (1,), 1, 1.0, False),
        ("correlated_gaussian", (0,), (1,), 1, 1.0, False),
        ("smooth_drift", (0,), (1,), 1, 1.0, False),
        ("baseline_step", (0, 24), (0.65, 0.35), 1, 1.0, False),
        ("isolated_spikes", (0,), (1,), 1, 1.0, False),
        ("two_state", (0, 24), (0.82, 0.18), 12, 1.0, True),
        ("four_state", (-22, 0, 22, 44), (0.14, 0.68, 0.12, 0.06), 12, 1.0, True),
        ("three_clear", (-24, 0, 24), (0.17, 0.70, 0.13), 12, 1.0, True),
        ("three_overlapping", (-8, 0, 8), (0.17, 0.70, 0.13), 12, 2.0, True),
        ("three_rare", (-24, 0, 24), (0.004, 0.989, 0.007), 4, 1.0, True),
        ("three_fast", (-24, 0, 24), (0.15, 0.68, 0.17), n // 9, 1.0, True),
        ("three_few_visits", (-24, 0, 24), (0.16, 0.68, 0.16), 2, 1.0, True),
        ("five_clear", (-44, -22, 0, 22, 44), (0.07, 0.15, 0.58, 0.14, 0.06), 12, 1.0, True),
        ("five_overlapping", (-16, -8, 0, 8, 16), (0.07, 0.15, 0.58, 0.14, 0.06), 12, 1.7, True),
        ("five_rare_outer", (-44, -22, 0, 22, 44), (0.003, 0.12, 0.755, 0.115, 0.007), 5, 1.0, True),
        ("five_asymmetric", (-39, -15, 0, 25, 52), (0.06, 0.15, 0.61, 0.12, 0.06), 12, 1.0, True),
    )
    traces, records = [], []
    for scenario_id, (scenario, levels, weights, visits, multiplier, is_rtn) in enumerate(scenarios):
        for replicate in range(CONTROL_REPEATS):
            rng = np.random.default_rng([CONTROL_SEED, sensor_id, scenario_id, replicate])
            sigma = default_sigma * multiplier
            sigma *= rng.uniform(0.90, 1.10)
            amplitude = np.asarray(levels) * rng.uniform(0.88, 1.12)
            state = _state_train(n, weights, visits, rng) if is_rtn else np.zeros(n, dtype=np.int8)
            if scenario == "baseline_step":
                state[int(n * rng.uniform(0.25, 0.75)):] = 1
            noise = rng.normal(0.0, sigma, n)
            if scenario == "correlated_gaussian":
                rho = 0.90
                initialized = np.r_[rng.normal(0.0, sigma, 100), noise]
                noise = lfilter([np.sqrt(1 - rho ** 2)], [1, -rho], initialized)[100:]
            signal = amplitude[state] + noise
            if scenario == "smooth_drift":
                signal += 12 * np.sin(np.linspace(0, 2 * np.pi, n) + rng.uniform(0, 2 * np.pi))
            if scenario == "isolated_spikes":
                spikes = rng.choice(n, size=max(3, n // 300), replace=False)
                signal[spikes] += rng.choice([-1, 1], size=len(spikes)) * (10 * sigma)
            baseline = float(rng.integers(950, 1050))
            trace = np.rint(baseline + signal).astype(np.int16)
            traces.append(trace)
            centered = baseline - float(np.median(trace))
            target = len(levels) if (is_rtn and len(levels) in FAMILIES) or scenario in {"quiet", "correlated_gaussian"} else 0
            records.append({
                "scenario": scenario,
                "physical_states": len(levels) if is_rtn or scenario in {"quiet", "correlated_gaussian"} else 0,
                "exact_order_target": target,
                "is_rtn": is_rtn,
                "shuffled_from": -1,
                "centers": amplitude + centered,
                "occupancies": np.bincount(state, minlength=len(levels)) / n,
                "noise_sigma": sigma,
            })
            if scenario in {"three_clear", "five_clear"}:
                original = len(traces) - 1
                traces.append(rng.permutation(trace))
                records.append({**records[original], "scenario": scenario + "_shuffled", "physical_states": 0,
                                "exact_order_target": 0, "is_rtn": False, "shuffled_from": original})
    return np.asarray(traces), records


def generate(sensor, output):
    traces, records = _generate_controls(sensor)
    output.mkdir(parents=True, exist_ok=True)
    rows = CONTROL_REPEATS
    columns = len(records) // rows
    raw_path = output / "raw.npy"
    with atomic_file(raw_path) as file:
        np.save(file, np.ascontiguousarray(traces.reshape(rows, columns, -1).transpose(2, 0, 1)))
    table = {key: np.asarray([record[key] for record in records]) for key in records[0]
             if key not in {"centers", "occupancies"}}
    for key in ("centers", "occupancies"):
        table[key] = np.full((len(records), 5), np.nan)
        for destination, record in zip(table[key], records, strict=True):
            destination[:len(record[key])] = record[key]
    save_npz(output / "truth.npz", {"sensor": sensor, "raw_sha256": digest(raw_path), **table})


def _read_archive(directory, name):
    with np.load(directory / name, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _read_screen(prepared, raw_path, manifest=None):
    metadata = json.loads((prepared / "metadata.json").read_text())
    for path, expected in (
        (raw_path, metadata["raw_sha256"]),
        (prepared / "screen.npz", metadata["artifact_sha256"]["screen.npz"]),
        (manifest, metadata.get("ordered_frame_manifest_sha256")),
    ):
        if expected and (path is None or not path.is_file() or digest(path) != expected):
            raise ValueError("An input differs from the stack, screen or manifest used for preparation")
    return metadata, _read_archive(prepared, "screen.npz")


def _read_fit(prepared, directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["prepared_metadata_sha256"] != digest(prepared / "metadata.json"):
        raise ValueError("Fit run must come from the supplied common preparation")
    if metadata["fits_sha256"] != digest(directory / "fits.npz"):
        raise ValueError("Fit archive differs from the completed run digest")
    return _read_archive(directory, "fits.npz"), metadata


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _binary_metrics(expected, detected):
    tp = np.count_nonzero(expected & detected)
    fp = np.count_nonzero(~expected & detected)
    tn = np.count_nonzero(~expected & ~detected)
    fn = np.count_nonzero(expected & ~detected)
    return {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "specificity": _ratio(tn, tn + fp)}


def _count_labels(labels):
    return {str(key): int(value) for key, value in sorted(Counter(labels.tolist()).items())}


def _confusion(expected, predicted):
    return [{"expected": family, "predicted": _count_labels(predicted[expected == family])} for family in FAMILIES]


def _components(family, params):
    if family == 1:
        center, width = params
        return np.array([center]), np.array([1.0]), width
    if family == 3:
        left, right, center, offset, width = params
        return center + np.array([-offset, 0.0, offset]), np.array([left, 1 - left - right, right]), width
    left, right, outer_left, outer_right, center, inner, outer, width = params
    offsets = np.array([-outer, -inner, 0.0, inner, outer])
    weights = np.array([outer_left, left, 1 - left - right - outer_left - outer_right, right, outer_right])
    order = np.argsort(offsets)
    return center + offsets[order], weights[order], width


def _density_modes(centers, weights, width):
    grid = np.arange(centers.min() - 3 * width, centers.max() + 3 * width + 0.1, 0.1)
    scaled = (grid[:, None] - centers) / width
    derivative = -(np.exp(-scaled * scaled / 2) * scaled) @ weights
    indices = np.flatnonzero((derivative[:-1] > 0) & (derivative[1:] <= 0))
    fraction = derivative[indices] / (derivative[indices] - derivative[indices + 1])
    return grid[indices] + 0.1 * fraction


def _parameter_accuracy(truth, fit, flat, predicted, scope=None):
    result = {}
    for family in FAMILIES:
        key = f"g{family}_params"
        if key not in fit:
            continue
        included = (predicted[flat] == family) & (truth["exact_order_target"][flat] == family)
        if scope is not None:
            included &= scope[flat]
        differences = []
        evaluated_pixels = []
        normalized = []
        errors = fit[f"g{family}_errors"][included]
        for pixel, params, error in zip(flat[included], fit[key][included], errors, strict=True):
            if not np.all(np.isfinite(params)):
                continue
            centers, weights, width = _components(family, params)
            true_centers = truth["centers"][pixel, :family]
            true_weights = truth["occupancies"][pixel, :family]
            true_width = truth["noise_sigma"][pixel]
            differences.append([np.mean(abs(centers - true_centers)), np.mean(abs(weights - true_weights)), abs(width - true_width)])
            evaluated_pixels.append(int(pixel))
            middle = family // 2
            shifts = true_centers[middle + 1:] - true_centers[middle]
            if not np.allclose(shifts, true_centers[middle] - true_centers[:middle][::-1]):
                continue
            side_order = [middle + step for level in range(1, middle + 1) for step in (-level, level)]
            truth_params = np.r_[true_weights[side_order], true_centers[middle], shifts, true_width]
            errors_valid = np.isfinite(error) & (error > 0)
            z = np.full(len(error), np.nan)
            z[errors_valid] = abs(params[errors_valid] - truth_params[errors_valid]) / error[errors_valid]
            normalized.append(z)
        if differences:
            measurements = np.asarray(differences)
            center, occupancy, width = np.median(measurements, axis=0)
            largest_center_error = measurements[:, 0].argmax()
            result[str(family)] = {"evaluated": len(differences), "median_center_mae_adu": float(center),
                                   "median_occupancy_mae": float(occupancy), "median_sigma_abs_error_adu": float(width),
                                   "max_center_mae_adu": float(measurements[largest_center_error, 0]),
                                   "max_center_mae_control_index": evaluated_pixels[largest_center_error]}
        if normalized:
            z = np.asarray(normalized)
            result[str(family)]["interval_checks"] = {
                name: {"evaluated": int(valid.sum()), "within_1_96_reported_sigma": int(np.count_nonzero(z[:, index] <= 1.96))}
                for index, name in enumerate(PARAMETER_NAMES[family]) for valid in [np.isfinite(z[:, index])]
            }
    return result


def _trace(raw, screen, metadata, row, col):
    centered = raw[:, row, col].astype(float) - float(screen["median"][row, col])
    clip = metadata.get("tile_clip_width_adu")
    if clip is None:
        clip = metadata["clip_multiplier"] * float(screen["rms"][row, col])
    outside = abs(centered) > clip
    if np.count_nonzero(outside) != screen["clipped_sample_count"][row, col]:
        raise ValueError("Trace reconstruction does not reproduce the shared clipping")
    centered[outside] = 0.0
    return centered


def score_synthetic(controls, prepared, runs):
    truth = _read_archive(controls, "truth.npz")
    raw_path = controls / "raw.npy"
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    metadata, screen = _read_screen(prepared, raw_path)
    if str(truth["sensor"]) != metadata["sensor"]:
        raise ValueError("Synthetic trace truth and preparation use different sensor settings")
    if "raw_sha256" in truth and str(truth["raw_sha256"]) != metadata["raw_sha256"]:
        raise ValueError("Synthetic truth file was generated for a different raw stack")
    ad = screen["ad_mask"].ravel()
    n = len(truth["is_rtn"])
    if ad.shape != (n,) or raw.shape[1:] != screen["ad_mask"].shape:
        raise ValueError("Synthetic truth, screen and raw tile dimensions disagree")
    evidence = []
    valid_edges = np.ones(raw.shape[0] - 1, dtype=bool)
    for row, col in np.ndindex(raw.shape[1:]):
        evidence.append(temporal_evidence(_trace(raw, screen, metadata, row, col), valid_edges))
    temporal = np.asarray([item["persistent_return"] for item in evidence])
    peaks = np.asarray([len(item["repeatable_peaks_adu"]) for item in evidence])
    true_rtn = truth["is_rtn"]
    target = truth["exact_order_target"]
    scenario = truth["scenario"]
    clear_controls = np.isin(scenario, ["quiet", "three_clear", "five_clear"])
    challenges = ("three_overlapping", "three_rare", "five_overlapping", "five_rare_outer", "five_asymmetric")
    summary = {
        "sensor": str(truth["sensor"]), "control_count": n, "seed": CONTROL_SEED,
        "screen": {"ad_rejections": int(ad.sum()), "rtn_screening": _binary_metrics(true_rtn, ad)},
        "temporal_only": _binary_metrics(true_rtn, temporal),
        "runs": {},
        "controls": [
            {"scenario": str(key), "pixels": int(subset.sum()), "ad_rejections": int(ad[subset].sum()),
             "temporal_flags": int(temporal[subset].sum()), "is_rtn": bool(true_rtn[subset][0]),
             "repeatable_peak_counts": _count_labels(peaks[subset]),
             "physical_states": int(truth["physical_states"][subset][0]), "exact_order_target": int(target[subset][0])}
            for key in np.unique(scenario) for subset in [scenario == key]
        ],
        "limitations": [
            "Control frequencies are by design. Precision here cannot estimate camera-wide precision.",
            "A 2-state or 4-state RTN pixel can be detected as RTN by the offered families. Exact order is unscored for these off-family cases and for artifacts.",
            "The asymmetric five-state case tests model misspecification. Disagreement or center error is possible even with converged optimizers.",
            "Shuffled controls retain pooled counts exactly, but have no simulated persistent state. AD dither and time-split counts can differ across matched peers.",
            "Parameter errors and interval checks condition on recovering the selected order. Interval checks also exclude asymmetric true centers and nonpositive or nonfinite reported errors.",
            "Measured temporal support depends on separation, repeats and cadence. Sparse, fast and few-visit switching can be missed.",
            "The fixed adjacency-excess threshold can be unreachable for highly imbalanced state occupancies, even at maximal adjacent agreement.",
        ],
    }
    matched = np.flatnonzero(truth["shuffled_from"] >= 0)
    originals = truth["shuffled_from"][matched]
    if any(not np.array_equal(np.sort(raw[:, a // raw.shape[2], a % raw.shape[2]]),
                              np.sort(raw[:, b // raw.shape[2], b % raw.shape[2]]))
           for a, b in zip(originals, matched, strict=True)):
        raise ValueError("Shuffled-control trace does not preserve its source sample distribution")
    decisions = {}
    for name, directory in runs.items():
        fit, fit_info = _read_fit(prepared, directory)
        flat = np.ravel_multi_index(fit["coords"].T, raw.shape[1:])
        if sorted(flat.tolist()) != list(range(n)):
            raise ValueError(f"Synthetic run {name} must fit every control exactly once; use --force-all")
        predicted = np.zeros(n, dtype=int)
        predicted[flat] = fit["final_class"]
        initial = np.zeros(n, dtype=int)
        initial[flat] = fit["initial_class"]
        penalized = np.zeros(n, dtype=int)
        penalized[flat] = fit["bic_class"]
        forced = predicted > 1
        detection = forced & ad
        decisions[name] = predicted, detection
        summary["runs"][name] = {
            "fit_frame_split": fit_info["fit_split"],
            "confusion": _confusion(target, predicted),
            "initial_confusion": _confusion(target, initial),
            "unreviewed_penalized_confusion": _confusion(target, penalized),
            "exact_order_accuracy": _ratio(np.count_nonzero((target != 0) & (target == predicted)), np.count_nonzero(target)),
            "clear_controls": {
                "count": int(clear_controls.sum()),
                "exact_order_recovered": int(np.count_nonzero(clear_controls & (target == predicted))),
                "rtn": _binary_metrics(true_rtn[clear_controls], detection[clear_controls]),
                "rtn_with_temporal_support": _binary_metrics(true_rtn[clear_controls], (detection & temporal)[clear_controls]),
                "parameter_recovery_when_correct_order": _parameter_accuracy(truth, fit, flat, predicted, clear_controls),
            },
            "challenging_controls": {
                key: {
                    "parameter_recovery_when_correct_order": _parameter_accuracy(truth, fit, flat, predicted, scenario == key),
                    "near_coincident_5g_fits": int(np.count_nonzero(fit["g5_coincident_shifts"] & (scenario[flat] == key)))
                    if "g5_coincident_shifts" in fit else None,
                }
                for key in challenges
            },
            "parameter_recovery_when_correct_order": _parameter_accuracy(truth, fit, flat, predicted),
            "rtn": _binary_metrics(true_rtn, detection),
            "rtn_initial": _binary_metrics(true_rtn, (initial > 1) & ad),
            "rtn_unreviewed_penalized": _binary_metrics(true_rtn, (penalized > 1) & ad),
            "rtn_if_screen_bypassed": _binary_metrics(true_rtn, forced),
            "rtn_with_temporal_support": _binary_metrics(true_rtn, detection & temporal),
            "shuffled_pairs": {"count": len(matched), "same_family": int(np.count_nonzero(predicted[matched] == predicted[originals])),
                               "source_detected": int(detection[originals].sum()), "shuffled_detected": int(detection[matched].sum()),
                               "source_temporal_flags": int(temporal[originals].sum()), "shuffled_temporal_flags": int(temporal[matched].sum())},
            "scenarios": [{"scenario": str(key), "predicted": _count_labels(predicted[subset]),
                           "rtn_detected": int(detection[subset].sum())}
                          for key in np.unique(scenario) for subset in [scenario == key]],
        }
    paired = []
    for first, second in combinations(decisions, 2):
        (a, detected_a), (b, detected_b) = decisions[first], decisions[second]
        correct_a, correct_b = (target != 0) & (target == a), (target != 0) & (target == b)
        gained, lost = detected_b & ~detected_a, detected_a & ~detected_b
        changes = {
            "first": first, "second": second, "changed_family": int(np.count_nonzero(a != b)),
            "exact_order_gained": int(np.count_nonzero(correct_b & ~correct_a)),
            "exact_order_lost": int(np.count_nonzero(correct_a & ~correct_b)),
            "true_rtn_detections_gained": int(np.count_nonzero(gained & true_rtn)),
            "true_rtn_detections_lost": int(np.count_nonzero(lost & true_rtn)),
            "false_rtn_detections_gained": int(np.count_nonzero(gained & ~true_rtn)),
            "false_rtn_detections_lost": int(np.count_nonzero(lost & ~true_rtn)),
            "changed_controls": [
                {"scenario": str(scenario[i]), "control_index": int(i), "target": int(target[i]), "is_rtn": bool(true_rtn[i]),
                 "first_family": int(a[i]), "second_family": int(b[i])} for i in np.flatnonzero(a != b)
            ],
        }
        paired.append(changes)
    summary["paired_controls"] = paired
    return summary


def _chronology(manifest, frame_count, derived_manifest=None):
    no_time = {"verified": False, "basis": "stored frame index", "reason": "Frame timestamps unavailable"}
    if not manifest.is_file():
        if derived_manifest is not None:
            raise ValueError("A derived chronology requires its original frame manifest")
        return np.arange(frame_count), None, no_time
    with manifest.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if [row["index"] for row in rows] != list(range(frame_count)):
        raise ValueError("Frame manifest indices do not match raw stack order and count")
    basis = "strict time order reconstructed from recorded FITS DATE-OBS values"
    if derived_manifest is not None:
        information = json.loads(derived_manifest.read_text())
        if information["source_frame_manifest_sha256"] != digest(manifest):
            raise ValueError("Derived chronology refers to a different original frame manifest")
        if set(information["source_keys"]) != {"DATE-OBS", "TIME-OBS"}:
            raise ValueError("Derived chronology must document FITS DATE-OBS and TIME-OBS as its source")
        observations = information["observations"]
        if [(row["index"], row["name"]) for row in observations] != [(row["index"], row["name"]) for row in rows]:
            raise ValueError("Derived chronology indices or file names differ from the original manifest")
        rows = observations
        basis = "strict time order reconstructed from combined FITS DATE-OBS and TIME-OBS values"
    if not all(row.get("date_obs") for row in rows):
        return np.arange(frame_count), None, no_time
    try:
        times = [datetime.fromisoformat(row["date_obs"].replace("Z", "+00:00")) for row in rows]
        epoch = times[0]
        elapsed = np.array([(time - epoch).total_seconds() for time in times])
    except (ValueError, TypeError):
        return np.arange(frame_count), None, {**no_time, "reason": "Incompatible observation timestamps"}
    order = np.argsort(elapsed, kind="stable")
    cadence = np.diff(elapsed[order])
    if not len(cadence) or np.any(cadence <= 0):
        return np.arange(frame_count), None, {**no_time, "reason": "Observation timestamps lack unique timing"}
    typical = float(np.median(cadence))
    valid_edges = cadence <= 3 * typical
    return order, valid_edges, {
        "verified": True, "basis": basis,
        "median_sampling_interval_seconds": typical, "gaps_excluded": int(np.count_nonzero(~valid_edges)),
        "chronology_required_reordering": bool(np.any(order != np.arange(frame_count))),
    }


def _finite_number(value):
    return float(value) if np.isfinite(value) else None


def _fit_value(fit, field, size):
    return fit.get(field, np.full(size, np.nan))


def _paired_cost(first, second):
    valid = np.isfinite(first) & np.isfinite(second)
    left, right = first[valid], second[valid]
    if not len(left):
        return {"pairs": 0}
    margin = np.maximum(0.01 * np.minimum(left, right), 1e-10)
    first_sum, second_sum = left.sum(), right.sum()
    return {"pairs": len(left), "first_lower_by_margin": int(np.count_nonzero(left + margin < right)),
            "second_lower_by_margin": int(np.count_nonzero(right + margin < left)),
            "first_sum": float(first_sum), "second_sum": float(second_sum),
            "relative_change_in_sum": _ratio(second_sum - first_sum, first_sum),
            "median_second_minus_first": float(np.median(right - left))}


def _identifiability_flags(fit, selected):
    weak, overlap = np.zeros(len(selected), dtype=bool), np.zeros(len(selected), dtype=bool)
    for family in FAMILIES[1:]:
        params = fit.get(f"g{family}_params")
        if params is None:
            continue
        for index in np.flatnonzero(selected == family):
            centers, weights, sigma = _components(family, params[index])
            weak[index] = np.any(weights < 0.005)
            overlap[index] = bool(np.min(np.diff(centers)) < 2 * sigma)
    return weak, overlap


def _fit_comparison(first, second):
    first_ids, second_ids = first["candidate_index"], second["candidate_index"]
    common, first_idx, second_idx = np.intersect1d(first_ids, second_ids, return_indices=True)
    left = {key: value[first_idx] for key, value in first.items() if value.ndim and len(value) == len(first_ids)}
    right = {key: value[second_idx] for key, value in second.items() if value.ndim and len(value) == len(second_ids)}
    if not np.array_equal(left["coords"], right["coords"]):
        raise ValueError("Two runs map a shared candidate ID to different coordinates")
    a, b = left["final_class"], right["final_class"]
    first_weak, first_overlap = _identifiability_flags(left, a)
    second_weak, second_overlap = _identifiability_flags(right, b)
    flags = {
        "different_initial_family": left["initial_class"] != right["initial_class"],
        "different_penalized_family_before_review": left["bic_class"] != right["bic_class"],
        "favored_component_weight_below_0_5_percent": first_weak | second_weak,
        "favored_component_centers_within_two_fitted_sigma": first_overlap | second_overlap,
        "different_review_pass_for_a_competing_family": np.zeros(len(common), dtype=bool),
        "different_optimizer_availability_for_a_competing_family": np.zeros(len(common), dtype=bool),
        "different_optimizer_convergence_for_a_competing_family": np.zeros(len(common), dtype=bool),
        "different_active_bounds_for_a_competing_family": np.zeros(len(common), dtype=bool),
        "same_family_weighted_cost_difference_over_1_percent": np.zeros(len(common), dtype=bool),
        "penalized_score_gap_between_chosen_families_at_most_two": np.zeros(len(common), dtype=bool),
    }
    effects = {}
    selected_heldout = [np.full(len(common), np.nan), np.full(len(common), np.nan)]
    for family in FAMILIES:
        prefix = f"g{family}_"
        x, y = [_fit_value(fit, prefix + "weighted_sse", len(common)) for fit in (left, right)]
        competing = (a == family) | (b == family)
        review_x = _fit_value(left, prefix + "review_pass", len(common)) == 1
        review_y = _fit_value(right, prefix + "review_pass", len(common)) == 1
        flags["different_review_pass_for_a_competing_family"] |= competing & (review_x != review_y)
        flags["different_optimizer_availability_for_a_competing_family"] |= competing & (np.isfinite(x) != np.isfinite(y))
        converged_x = _fit_value(left, prefix + "converged", len(common)) == 1
        converged_y = _fit_value(right, prefix + "converged", len(common)) == 1
        flags["different_optimizer_convergence_for_a_competing_family"] |= competing & (converged_x != converged_y)
        bounds_key = prefix + "active_bounds"
        if bounds_key in left and bounds_key in right:
            flags["different_active_bounds_for_a_competing_family"] |= (
                competing & np.any(left[bounds_key] != right[bounds_key], axis=1)
            )
        flags["same_family_weighted_cost_difference_over_1_percent"] |= (
            competing & (abs(x - y) > np.maximum(0.01 * np.minimum(x, y), 1e-10))
        )
        family_metrics = {"training_weighted_sse": _paired_cost(x, y)}
        for field in ("unweighted_sse", "heldout_weighted_sse", "heldout_unweighted_sse"):
            costs = [_fit_value(fit, prefix + field, len(common)) for fit in (left, right)]
            family_metrics[field] = _paired_cost(*costs)
        for fit, labels, selected in zip((left, right), (a, b), selected_heldout, strict=True):
            chosen = labels == family
            scores = _fit_value(fit, prefix + "heldout_weighted_sse", len(common))
            selected[chosen] = scores[chosen]
        error_key = prefix + "errors"
        if error_key in left and error_key in right:
            math_errors = left[error_key], right[error_key]
            family_metrics["first_positive_finite_errors"] = int(np.count_nonzero(np.isfinite(math_errors[0]) & (math_errors[0] > 0)))
            family_metrics["second_positive_finite_errors"] = int(np.count_nonzero(np.isfinite(math_errors[1]) & (math_errors[1] > 0)))
            joint = np.isfinite(math_errors[0]) & np.isfinite(math_errors[1]) & (math_errors[0] > 0) & (math_errors[1] > 0)
            family_metrics["second_to_first_median_reported_error_ratio_by_parameter"] = [
                float(np.median(math_errors[1][use, column] / math_errors[0][use, column])) if np.any(use) else None
                for column, use in enumerate(joint.T)
            ]
        effects[str(family)] = family_metrics

    agreements = np.count_nonzero(a == b)
    labels = []
    for first_label in np.unique(a):
        for second_label in np.unique(b[a == first_label]):
            included = (a == first_label) & (b == second_label)
            if first_label != second_label:
                near = np.zeros(len(common), dtype=bool)
                for fit in (left, right):
                    x = _fit_value(fit, f"g{first_label}_bic", len(common))
                    y = _fit_value(fit, f"g{second_label}_bic", len(common))
                    near |= np.isfinite(x) & np.isfinite(y) & (abs(x - y) <= 2)
                flags["penalized_score_gap_between_chosen_families_at_most_two"] |= included & near
            labels.append({"first_label": int(first_label), "second_label": int(second_label), "count": int(included.sum()),
                           "flags": {key: int((included & flag).sum()) for key, flag in flags.items()},
                           "final_family_heldout_weighted_sse": _paired_cost(*(scores[included] for scores in selected_heldout))})
    result = {
        "common_candidates": len(common), "only_first": len(first_ids) - len(common), "only_second": len(second_ids) - len(common),
        "exact_family_agreement": _ratio(agreements, len(common)), "family_disagreements": len(common) - int(agreements),
        "label_pairs": labels, "same_family_comparison": effects,
        "final_family_heldout_weighted_sse": _paired_cost(*selected_heldout),
    }
    if "r2_triggered" in right:
        cohorts = {"second_triggered": right["r2_triggered"].astype(bool), "final_family_changed": a != b}
        for family in FAMILIES[1:]:
            for flag in ("triggered", "accepted"):
                key = f"r2_g{family}_{flag}"
                if key in right:
                    cohorts[key] = right[key].astype(bool)
        result["refinement_cohorts"] = {
            key: {
                "common_candidates": int(use.sum()),
                "family_disagreements": int(np.count_nonzero(use & (a != b))),
                "final_family_heldout_weighted_sse": _paired_cost(*(scores[use] for scores in selected_heldout)),
                "same_family_heldout_weighted_sse": {
                    str(family): _paired_cost(*(_fit_value(fit, f"g{family}_heldout_weighted_sse", len(common))[use]
                                                for fit in (left, right))) for family in FAMILIES
                },
            }
            for key, use in cohorts.items()
        }
    return result


def _pixel_fit(fit, index, observed_bounds):
    selected = int(fit["final_class"][index])
    outcome = {"initial": int(fit["initial_class"][index]), "penalized": int(fit["bic_class"][index]), "final": selected, "families": {}}
    for family in FAMILIES:
        prefix = f"g{family}_"
        if prefix + "params" not in fit:
            continue
        fields = ("weighted_sse", "bic", "heldout_weighted_sse", "jacobian_rank", "condition_number", "start_index")
        details = {key: _finite_number(fit[prefix + key][index]) for key in fields if prefix + key in fit}
        details.update({key: bool(fit[prefix + key][index]) for key in ("review_pass", "converged", "covariance_valid") if prefix + key in fit})
        if prefix + "active_bounds" in fit:
            details["active_bounds"] = fit[prefix + "active_bounds"][index].tolist()
        params = fit[prefix + "params"][index]
        if np.all(np.isfinite(params)):
            centers, weights, sigma = _components(family, params)
            details.update(centers_adu=centers.tolist(), weights=weights.tolist(), sigma_adu=float(sigma))
            if sigma > 0:
                modes = _density_modes(centers, weights, sigma)
                low, high = observed_bounds
                details["density_modes_adu"] = modes.tolist()
                details["density_modes_outside_observed_range"] = int(np.count_nonzero((modes < low) | (modes > high)))
        details["errors"] = [_finite_number(value) for value in fit[prefix + "errors"][index]]
        outcome["families"][str(family)] = details
    return outcome


def _evidence_tier(family, evidence):
    if evidence.get("persistent_return"):
        return "corroborated" if family > 1 else "temporal_support_only"
    if family > 1:
        return "marginal_only" if "persistent_return" in evidence else "marginal_with_unknown_chronology"
    return "no_positive_evidence"


def _stratified_traces(fits, raw, screen, metadata, order, valid_edges, per_stratum):
    ids = next(iter(fits.values()))["candidate_index"]
    for fit in fits.values():
        ids = np.intersect1d(ids, fit["candidate_index"])
    locations = {}
    for name, fit in fits.items():
        index_order = np.argsort(fit["candidate_index"])
        locations[name] = index_order[np.searchsorted(fit["candidate_index"][index_order], ids)]
    reference = next(iter(fits))
    reference_rows = locations[reference]
    coords = fits[reference]["coords"][reference_rows]
    global_coords = fits[reference]["sensor_coords"][reference_rows]
    strata = np.column_stack([fit["final_class"][locations[name]] for name, fit in fits.items()])
    groups, assignments = np.unique(strata, axis=0, return_inverse=True)
    assignments = assignments.ravel()
    rng = np.random.default_rng(63907)
    summary, examples = [], []
    for code, labels in enumerate(groups):
        eligible = np.flatnonzero(assignments == code)
        selected = np.sort(rng.choice(eligible, min(per_stratum, len(eligible)), replace=False))
        peaks = Counter()
        returning = 0
        for pixel in selected:
            row, col = coords[pixel]
            trace = _trace(raw, screen, metadata, row, col)
            evidence = temporal_evidence(trace[order], valid_edges)
            peaks[len(evidence["repeatable_peaks_adu"])] += 1
            returning += evidence.get("persistent_return", False)
            examples.append({
                "yx": coords[pixel].tolist(), "sensor_yx": global_coords[pixel].tolist(),
                "candidate_index": int(ids[pixel]), "evidence": evidence,
                "ad_statistic": _finite_number(screen["ad"][row, col]),
                "clipped_samples": int(screen["clipped_sample_count"][row, col]),
                "rtn_evidence_tier": {name: _evidence_tier(family, evidence) for name, family in zip(fits, labels, strict=True)},
                "fits": {name: _pixel_fit(fit, locations[name][pixel], (trace.min(), trace.max())) for name, fit in fits.items()},
            })
        summary.append({
            "families": {name: int(label) for name, label in zip(fits, labels, strict=True)},
            "population": len(eligible), "sampled": len(selected), "repeatable_peak_counts": dict(sorted(peaks.items())),
            "persistent_return_count": int(returning) if valid_edges is not None else None,
        })
    return summary, examples


def audit_real(prepared, runs, raw_path, manifest, per_stratum, pixel_split="all", chronology_manifest=None):
    metadata, screen = _read_screen(prepared, raw_path, manifest)
    raw = open_frames(raw_path, metadata.get("raw_layout", "frames-first"))
    if raw.shape[1:] != screen["median"].shape:
        raise ValueError("Real raw tile and prepared screen dimensions disagree")
    fits = {}
    fit_frame_splits = set()
    for name, directory in runs.items():
        fit, fit_info = _read_fit(prepared, directory)
        ids = fit["candidate_index"]
        if len(np.unique(ids)) != len(ids) or not np.array_equal(fit["coords"], screen["coords"][ids]):
            raise ValueError("Fit rows do not match the shared preparation candidate index and coordinates")
        if not np.array_equal(fit["split"], screen["split"][ids]):
            raise ValueError("Fit rows have different pixel splits from the common preparation")
        if pixel_split != "all":
            chosen = fit["split"] == int(pixel_split == "heldout")
            fit = {key: value[chosen] for key, value in fit.items()}
        fits[name] = fit
        fit_frame_splits.add(fit_info["fit_split"])
    if len(fit_frame_splits) != 1:
        raise ValueError("Compare runs fitted on the same frame split")
    order, valid_edges, chronology = _chronology(manifest, len(raw), chronology_manifest)
    groups, examples = _stratified_traces(fits, raw, screen, metadata, order, valid_edges, per_stratum)
    return {
        "sensor": metadata["sensor"],
        "fit_frame_split": fit_frame_splits.pop(),
        "audit_pixel_split": pixel_split,
        "pairwise": [{"first": first, "second": second, **_fit_comparison(fits[first], fits[second])}
                     for first, second in combinations(fits, 2)],
        "temporal_sample": {"chronology": chronology, "strata": groups, "examples": examples},
        "limitations": [
            "The real tile has no independent per-pixel physical state labels. Pairwise agreement and score differences are not camera-wide precision or recall.",
            "Disagreement flags can overlap. They describe measured differences, support and fit identifiability rather than establishing a unique causal mechanism.",
            "Repeatable histogram peaks use 2 ADU smoothing and a fixed prominence and support rule in both sequence halves. Weak or close states can remain unresolved.",
            "Returning-state evidence requires at least one pair of repeated, locally persistent states with evidence for transitions in both directions. Correlated noise and nonstationarity can imitate switching. The result is neither a verified state count nor a dwell-time estimate.",
            "The fixed adjacency-excess threshold can be unreachable for highly imbalanced state occupancies. The fraction of possible excess is descriptive and is not used to change the frozen flag.",
            "Temporally audited examples are a fixed sample per joint-label stratum. The conditional stratum counts are not an unweighted tile prevalence estimate.",
            "Finite covariance-derived parameter errors are conditional on the fitted family and optimizer point. Overlap, active bounds and dependence can invalidate usual local uncertainty interpretations.",
        ],
    }


def _run_directories(specs):
    inputs = {}
    for spec in specs:
        name, delimiter, directory = spec.partition("=")
        if not delimiter or not name or not directory or name in inputs:
            raise ValueError("Use unique --run name=directory specifications")
        inputs[name] = Path(directory)
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    controls = actions.add_parser("generate", help="Create frozen synthetic traces and physical truth")
    controls.add_argument("--sensor", choices=SENSOR_FRAMES, required=True)
    controls.add_argument("--out", type=Path, required=True)
    scoring = actions.add_parser("score-synthetic", help="Score shared-fit outputs against synthetic truth")
    scoring.add_argument("--controls", type=Path, required=True)
    real = actions.add_parser("audit-real", help="Compare fixed real fits and audit sampled trace evidence")
    real.add_argument("--raw", type=Path, required=True)
    real.add_argument("--frames", type=Path, help="JSON-lines frame manifest with date_obs and index")
    real.add_argument("--chronology-manifest", type=Path, help="derived DATE-OBS and TIME-OBS values linked to the saved frame manifest")
    real.add_argument("--per-stratum", type=int, default=16)
    real.add_argument("--pixel-split", choices=("all", "development", "heldout"), default="all")
    for action in (scoring, real):
        action.add_argument("--prepared", type=Path, required=True)
        action.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
        action.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "generate":
        generate(args.sensor, args.out)
        return
    runs = _run_directories(args.run)
    if args.action == "score-synthetic":
        result = score_synthetic(args.controls, args.prepared, runs)
    else:
        if len(runs) < 2 or args.per_stratum < 1:
            parser.error("The real audit requires at least two named runs and a positive stratum size")
        manifest = args.frames or (args.raw.parent / "frames.jsonl")
        result = audit_real(args.prepared, runs, args.raw, manifest, args.per_stratum, args.pixel_split, args.chronology_manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, result)


if __name__ == "__main__":
    main()
