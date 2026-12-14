"""Render the RTN comparison and lossless pixel explorer as a local HTML file."""

import argparse
import base64
import gzip
from html import escape
from itertools import combinations
import json
from pathlib import Path
import re
from urllib.parse import quote

import numpy as np

from .compare_data import atomic_file, digest, read_json


ASSETS = Path(__file__).with_name("report_assets")
LABELS = (1, 3, 5, 0)
LABEL_COLORS = {1: "#6e9aaf", 3: "#25716e", 5: "#a84f27", 0: "#4e5368"}
PAIR_COLORS = {1: "#24706c", 2: "#a84f27", 3: "#8e9da8"}
PAPER_COUNTS = {"c4": (1000, 14432, 12505, 1927, None), "c5": (10000, 14530, 10484, 3340, 706)}
SUMMARY_FIELDS = {"weighted_sse": "Weighted SSE", "unweighted_sse": "Unweighted SSE",
                  "heldout_weighted_sse": "Held-out weighted SSE", "heldout_unweighted_sse": "Held-out unweighted SSE"}
FAMILY_KEY = re.compile(r"g([135])_(.+)")
REFINEMENT_KEY = re.compile(r"r2_g([135])_(.+)")
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")


def html(value):
    return escape(str(value), quote=True)


def group(value):
    return "—" if value is None else f"{value:,}"


def number(value):
    return "—" if value is None or not np.isfinite(value) else f"{value:.5g}"


def percent(numerator, denominator):
    return f"{numerator / denominator:.2%}" if denominator else "—"


def label(family):
    return "Failed" if family == 0 else f"{family}G"


def integer_labels(values):
    return {family: int(np.count_nonzero(values == family)) for family in LABELS}


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def array_column(array):
    """Preserve all finite float64 values and nonfinite masks losslessly in the browser."""
    array = np.asarray(array)
    if array.dtype.kind == "f":
        dtype, key = "<f8", "f8"
    elif array.dtype.kind == "b":
        dtype, key = "u1", "b1"
    elif array.dtype == np.uint8:
        dtype, key = "u1", "u1"
    elif array.dtype.kind in "iu":
        size = np.iinfo(np.int32)
        if array.size and (array.min() < size.min or array.max() > size.max):
            raise ValueError("An embedded numeric field exceeds the int32 range")
        dtype, key = "<i4", "i4"
    else:
        raise ValueError("The report requires numeric or boolean arrays")
    raw = np.asarray(array, dtype=dtype, order="C").tobytes()
    return {"dtype": key, "shape": list(array.shape), "bytes": base64.b64encode(raw).decode("ascii")}


def finite_list(array):
    return [float(value) if np.isfinite(value) else None for value in array.reshape(-1)]


def table(headers, rows, *, caption=None, numeric=(), css=""):
    numeric = set(numeric)
    title = f"<caption>{html(caption)}</caption>" if caption else ""
    classes = lambda index: ' class="num"' if index in numeric else ""
    head = "".join(f'<th scope="col"{classes(index)}>{html(value)}</th>' for index, value in enumerate(headers))
    body = []
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            if index == 0:
                cells.append(f'<th scope="row">{html(value)}</th>')
            else:
                cells.append(f"<td{classes(index)}>{html(value)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-wrap"><table class="{css}">{title}<thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def paragraph(text, *, css=""):
    return f'<p class="{css}">{html(text)}</p>'


def url_for(path, output):
    from os.path import relpath

    return quote(relpath(path, output.parent))


def link(path, output, text):
    return f'<a href="{html(url_for(path, output))}">{html(text)}</a>'


def read_run(config, base, screen, prepared_digest, sensor):
    run = dict(config)
    if not ID.fullmatch(run["id"]):
        raise ValueError("Run identifiers must be simple ASCII stems")
    directory = (base / run["path"]).resolve()
    data = archive(directory / "fits.npz")
    metadata = read_json(directory / "metadata.json")
    if metadata["sensor"] != sensor:
        raise ValueError("Fit archive and prepared sensor differ")
    if metadata["prepared_metadata_sha256"] != prepared_digest:
        raise ValueError("Fit references different prepared metadata")
    if metadata["fits_sha256"] != digest(directory / "fits.npz"):
        raise ValueError("Fit metadata does not match the saved arrays")
    if "trials_sha256" in metadata and metadata["trials_sha256"] != digest(directory / "trials.npz"):
        raise ValueError("Fit metadata does not match its saved trial arrays")
    indices = data["candidate_index"]
    if (indices.ndim != 1 or len(np.unique(indices)) != len(indices) or
            np.any(indices < 0) or np.any(indices >= len(screen["coords"]))):
        raise ValueError("Fit rows do not have unique valid candidate indices")
    for name in ("coords", "sensor_coords", "split"):
        if not np.array_equal(data[name], screen[name][indices]):
            raise ValueError(f"Fit archive has inconsistent {name}")
    for field in ("initial_class", "final_class", "bic_class"):
        if data[field].shape != indices.shape or not np.isin(data[field], LABELS).all():
            raise ValueError(f"Fit archive has invalid {field} labels")
    run.setdefault("round", 1)
    run.setdefault("scope", "full" if len(indices) == len(screen["coords"]) else metadata.get("pixel_split", "subset"))
    if run["scope"] == "full" and len(indices) != len(screen["coords"]):
        raise ValueError("A full fit archive must cover every candidate")
    run.setdefault("label", run["id"])
    if run.get("telemetry"):
        telemetry_path = (base / run["telemetry"]).resolve()
        run["telemetry_path"] = telemetry_path
        run["hardware"] = read_json(telemetry_path)
    run.update(data=data, metadata=metadata, directory=directory)
    return run


def pack_changes(values, baseline):
    if baseline is None or values.shape != baseline.shape or values.dtype != baseline.dtype:
        return array_column(values)
    if not len(values):
        return {"kind": "base"}
    first = np.ascontiguousarray(values).view(np.uint8).reshape((len(values), -1))
    second = np.ascontiguousarray(baseline).view(np.uint8).reshape((len(values), -1))
    changed = np.flatnonzero(np.any(first != second, axis=1))
    if not len(changed):
        return {"kind": "base"}
    row_bytes = first.shape[1]
    if len(changed) * (row_bytes + 4) >= len(values) * row_bytes:
        return array_column(values)
    return {"kind": "patch", "indices": array_column(changed), "data": array_column(values[changed])}


def pack_run(run, baseline=None):
    data = run["data"]
    reference = baseline["data"] if baseline else {}
    family_columns = {}
    for name, values in data.items():
        match = FAMILY_KEY.fullmatch(name)
        extra = REFINEMENT_KEY.fullmatch(name)
        if match is None and extra is None:
            continue
        family, field = (match or extra).groups()
        if extra:
            field = "r2_" + field
        if values.shape[0] != len(data["candidate_index"]) or not 1 <= values.ndim <= 3:
            raise ValueError(f"Invalid shape for per-pixel fit field {name}")
        family_columns.setdefault(family, {})[field] = pack_changes(values, reference.get(name))
    return {
        "id": run["id"], "label": run["label"],
        **({"baseline": baseline["id"]} if baseline else {}),
        "parameters": run["metadata"].get("parameter_names", {}),
        "indices": array_column(data["candidate_index"]),
        "labels": {key: array_column(data[f"{key}_class"]) for key in ("initial", "final", "bic")},
        "families": family_columns,
    }


def pack_runs(runs):
    methods = []
    completed = {}
    for run in runs:
        meta = run["metadata"]
        baseline = completed.get(meta.get("baseline_fits_sha256"))
        if baseline is not None and not np.array_equal(run["data"]["candidate_index"], baseline["data"]["candidate_index"]):
            baseline = None
        methods.append(pack_run(run, baseline))
        completed[meta["fits_sha256"]] = run
    return methods


def pack_hist(hist, expected):
    offsets = hist["offsets"]
    if (hist["left_center"].shape != (expected,) or offsets.shape != (expected + 1,) or offsets[0] != 0
            or offsets[-1] != len(hist["counts"]) or np.any(np.diff(offsets) < 0)):
        raise ValueError("Invalid histogram grid offsets")
    for name in ("train_counts", "test_counts"):
        if name in hist and hist[name].shape != hist["counts"].shape:
            raise ValueError("Invalid histogram partition offsets")
    return {"left": array_column(hist["left_center"]), "offsets": array_column(offsets),
            **{name: array_column(hist[name]) for name in ("counts", "train_counts", "test_counts") if name in hist}}


def read_pilot(config, base, output, screen, prepared_digest, runs, sensor):
    directory = (base / config["path"]).resolve()
    trial_path = directory / "trial.npz"
    info_path = directory / "metadata.json"
    metadata = read_json(info_path)
    if metadata["sensor"] != sensor or metadata["prepared_metadata_sha256"] != prepared_digest:
        raise ValueError("A polish trial refers to a different prepared sensor")
    if digest(trial_path) != metadata["trial_sha256"]:
        raise ValueError("Polish trial metadata does not match the saved arrays")
    source = next((run for run in runs if digest(run["directory"] / "metadata.json") == metadata["baseline_metadata_sha256"]), None)
    if source is None:
        raise ValueError("A polish trial requires its baseline run")
    data = archive(trial_path)
    ids = data["candidate_index"]
    if (ids.ndim != 1 or len(np.unique(ids)) != metadata["tested_rows"] or np.any(ids < 0)
            or np.any(ids >= len(screen["coords"])) or not np.array_equal(data["coords"], screen["coords"][ids])):
        raise ValueError("Polish trial does not match the prepared candidate coordinates")
    if np.any(screen["split"][ids] != 0):
        raise ValueError("Development polish trial contains held-out coordinates")
    name = config.get("label", f"Round 2 development polish · {source['label']}")
    expected = metadata["metrics_by_trigger"]
    descriptions = {
        "0": "Sampled outside the trigger conditions",
        "1": "Projected 3G start cuts weighted SSE by more than 1%",
        "2": "5G gain covers the 1G-to-3G penalty, with at least 35% of the 1G-to-5G gain remaining between 3G and 5G",
        "3": "Both projection and remaining-gain triggers",
    }
    table_rows = []
    for key, counts in expected.items():
        table_rows.append((descriptions.get(key, metadata["triggers"][key]), *(group(counts[field]) for field in
                           ("eligible", "tested", "weighted_improved", "weighted_improved_over_one_percent", "final_family_changed"))))
    changed = int(np.count_nonzero(data["old_final"] != data["new_final"]))
    timings = quick_resources(directory)
    cpu = timings["user_seconds"] + timings["system_seconds"] if timings else None
    rss = timings["max_rss_kib"] / 1024 if timings else None
    count_rows = [(role, *(group(counts[family]) for family in LABELS)) for role, counts in
                  (("Baseline labels on checked subset", integer_labels(data["old_final"])),
                   ("Trial labels on checked subset", integer_labels(data["new_final"])))]
    markup = [
        f'<details><summary>{html(name)}</summary>',
        paragraph(f"{group(metadata['tested_rows'])} tested development coordinates among {group(metadata['development_eligible'])} eligible. {group(changed)} changed final labels. The trial projects the inner and outer 5G pairs separately into the 3G model and uses the resulting fits as extra starting points. It admits a proposed 3G solution when the weighted objective improves and the review accepts it, then reapplies final selection."),
        table(("Trigger", "Eligible", "Tested", "Lower weighted SSE", "SSE lower >1%", "Final-label changes"), table_rows, numeric=range(1, 6)),
        table(("Checked subset", "1G", "3G", "5G", "Failed"), count_rows, numeric=range(1, 5)),
        table(("Trial", "Polish wall (s)", "Total application wall (s)", "Process CPU (s)", "Largest process RSS (MiB)", "Extra evaluations"),
              [(name, number(metadata["polish_wall_seconds"]), number(metadata["pilot_wall_seconds"]), number(cpu), number(rss), group(metadata["total_extra_nfev"]))],
              numeric=range(1, 6)),
        f'<p class="note">{link(trial_path, output, "Development trial arrays")} · {link(info_path, output, "Trial metadata")}</p></details>',
    ]
    fit_fields = {key.removeprefix("trial_g3_"): array_column(values)
                  for key, values in data.items() if key.startswith("trial_g3_")}
    packed = {
        "id": config.get("id", "diagnostic-polish"), "label": name,
        "parameters": source["metadata"].get("parameter_names", {}),
        "indices": array_column(ids),
        "labels": {key: array_column(data[col]) for key, col in {
            "final": "new_final", "prior": "old_final", "priorSse": "old_weighted_sse",
            "projectedSse": "projected_sse", "trigger": "trigger", "accepted": "accepted_weighted_improvement",
            "eligible": "eligible_for_reviewed_choice",
        }.items()},
        "families": {"3": fit_fields}, "triggers": metadata["triggers"] | descriptions,
    }
    return "".join(markup), packed


def read_residual_pilot(config, base, output, screen, prepared_digest, runs, sensor):
    directory = (base / config["path"]).resolve()
    trial_path = directory / "trial.npz"
    info_path = directory / "metadata.json"
    metadata = read_json(info_path)
    if metadata["sensor"] != sensor or digest(trial_path) != metadata["trial_sha256"]:
        raise ValueError("Invalid residual-seed trial identity")
    controls = config.get("control_prepared")
    if controls:
        control_root = (base / controls).resolve()
        screen = archive(control_root / "screen.npz")
        prepared_digest = digest(control_root / "metadata.json")
        baseline_path = (base / config["baseline"]).resolve()
        baseline = read_json(baseline_path)
        name = f"Round 2 C5 residual seeds · {config['label']} controls"
    else:
        source = next((run for run in runs if digest(run["directory"] / "metadata.json") == metadata["baseline_metadata_sha256"]), None)
        if source is None:
            raise ValueError("A residual-seed trial requires its baseline run")
        baseline_path = source["directory"] / "metadata.json"
        baseline = source["metadata"]
        name = f"Round 2 C5 residual seeds · {config['label']} development block"
    if (metadata["prepared_metadata_sha256"] != prepared_digest
            or metadata["baseline_metadata_sha256"] != digest(baseline_path)):
        raise ValueError("Residual-seed trial provenance does not match the stored inputs")
    data = archive(trial_path)
    indices = data["candidate_index"]
    if (indices.shape != (metadata["tested_rows"],) or len(np.unique(indices)) != len(indices)
            or np.any(indices < 0) or np.any(indices >= len(screen["coords"]))
            or not np.array_equal(data["coords"], screen["coords"][indices])
            or np.any(screen["split"][indices] != 0)):
        raise ValueError("Residual-seed trial must match the development coordinates")
    diagnostics = []
    fields = ("seed_sse_improved_over_one_percent", "weighted_improved", "weighted_improved_over_one_percent",
              "weighted_improved_over_ten_percent", "eligible_for_reviewed_choice", "extra_nfev")
    for family, metrics in metadata["families"].items():
        diagnostics.append((f"{family}G", *(group(metrics[key]) for key in fields)))
    changes = int(np.count_nonzero(data["old_final"] != data["new_final"]))
    scope = "synthetic controls" if controls else "camera-block coordinates sampled across histogram lengths"
    markup = [f'<details><summary>{html(name)}</summary>',
              paragraph(f"{group(len(indices))} development {scope}. {group(changes)} final-label changes. Each alternative adds a mirrored side pair to the lower-order fit, evaluates a grid of shifts against the weighted residual, and optimizes from two separated starts."),
              table(("Mixture family", "Seed score lower >1%", "Fitted SSE lower", "Fitted SSE lower >1%",
                     "Fitted SSE lower >10%", "Admitted by review", "Extra evaluations"), diagnostics, numeric=range(1, 7)),
              table(("Selected labels on tested subset", "1G", "3G", "5G", "Failed"),
                    ((heading, *(group(value) for value in integer_labels(data[key]).values()))
                     for heading, key in (("Baseline", "old_final"), ("Residual seed trial", "new_final"))),
                    numeric=range(1, 5))]
    app = metadata.get("resources", {})
    time = quick_resources(directory)
    row = resource_rows(name, app, time, gpu_samples(directory / "nvidia-smi.csv"))
    markup.append(table(("Wall (s)", "CPU (s)", "Peak tree PSS (MiB)", "Largest process RSS (MiB)", "CUDA allocated (MiB)"),
                        [(row[1], row[2], row[5], row[7], row[8])], numeric=range(1, 5)))
    if controls:
        truth = archive((base / config["truth"]).resolve())
        flat = np.ravel_multi_index(data["coords"].T, screen["ad_mask"].shape)
        physical = truth["is_rtn"][flat]
        expected = truth["exact_order_target"][flat]
        screened = screen["ad_mask"].ravel()[flat]
        rows = []
        for heading, key in (("Baseline", "old_final"), ("Residual seed trial", "new_final")):
            predicted = data[key]
            true_positive = int(np.count_nonzero((predicted > 1) & screened & physical))
            false_positive = int(np.count_nonzero((predicted > 1) & screened & ~physical))
            correct = int(np.count_nonzero((expected != 0) & (predicted == expected)))
            denominator = int(np.count_nonzero(expected != 0))
            rows.append((heading, f"{correct} / {denominator}", group(true_positive), group(false_positive),
                         percent(true_positive, true_positive + false_positive), percent(true_positive, int(physical.sum()))))
        markup.append(table(("Control result", "Exact family recovered", "Marginal TP", "Marginal FP", "Precision", "Recall"),
                            rows, numeric=range(1, 6)))
    markup.append(f'<p class="note">{link(trial_path, output, "Residual-seed trial arrays")} · {link(info_path, output, "Trial metadata")}</p></details>')
    packed = None
    if not controls:
        families = {}
        for family in metadata["families"]:
            key = f"g{family}_"
            prefix = "trial_" + key
            families[family] = {field.removeprefix(prefix): array_column(values)
                                for field, values in data.items() if field.startswith(prefix)}
            families[family].update({field: array_column(data[key + field])
                                     for field in ("old_weighted_sse", "seed_weighted_sse", "accepted", "admissible")})
        packed = {"id": config.get("id", "diagnostic-residual-seeds"), "label": name,
                  "parameters": baseline.get("parameter_names", {}), "indices": array_column(indices),
                  "labels": {"final": array_column(data["new_final"]), "prior": array_column(data["old_final"])},
                  "families": families, "residual": True}
    return "".join(markup), packed


def distribution_chart(runs):
    width = 720
    line = 33
    height = 35 + line * len(runs)
    left, right = 181, 697
    figures = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Final class distribution by run" font-size="11">']
    for step in (0, 25, 50, 75, 100):
        x = left + (right - left) * step / 100
        figures.append(f'<path d="M{x},19V{height - 10}" stroke="#dde8ec"/><text x="{x}" y="15" text-anchor="middle">{step}%</text>')
    for row, run in enumerate(runs):
        y = 28 + line * row
        label_text = run["label"]
        short_label = label_text if len(label_text) <= 23 else label_text[:22] + "…"
        figures.append(f'<text x="11" y="{y + 14}"><title>{html(label_text)}</title>{html(short_label)}</text>')
        classes = run["data"]["final_class"]
        position = left
        for family, value in integer_labels(classes).items():
            if not value:
                continue
            size = (right - left) * value / len(classes)
            figures.append(f'<rect x="{position}" y="{y}" width="{size}" height="20" fill="{LABEL_COLORS[family]}"><title>{html(label(family))}: {group(value)} ({percent(value, len(classes))})</title></rect>')
            position += size
    figures.append("</svg>")
    swatches = "".join(f'<li><span class="swatch" style="background:{color}"></span>{label(family)}</li>'
                       for family, color in LABEL_COLORS.items())
    return '<figure>' + "".join(figures) + f'<ul class="swatches">{swatches}</ul><figcaption>Each bar shows final labels as a share of that run’s evaluated coordinates. The count table identifies partial runs.</figcaption></figure>'


def map_svg(matrix, colors, description):
    height, width = matrix.shape
    paths = []
    for value, color in colors.items():
        pieces = []
        for row, row_values in enumerate(matrix == value):
            edges = np.flatnonzero(np.diff(np.r_[False, row_values, False]))
            for first, last in edges.reshape(-1, 2):
                pieces.append(f"M{first} {row}h{last-first}v1h{first-last}z")
        paths.append(f'<path fill="{color}" d="{"".join(pieces)}"/>')
    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html(description)}" shape-rendering="crispEdges"><rect width="100%" height="100%" fill="#e1e9ed"/>{"".join(paths)}</svg>'


def compare_runs(left, right):
    first, second = left["data"], right["data"]
    common, a_idx, b_idx = np.intersect1d(first["candidate_index"], second["candidate_index"],
                                           assume_unique=True, return_indices=True)
    a, b = first["final_class"][a_idx], second["final_class"][b_idx]
    both_valid = (a > 0) & (b > 0)
    score = np.array([[np.count_nonzero((a == i) & (b == j)) for j in LABELS] for i in LABELS])
    return {"left": left, "right": right, "common": common, "ia": a_idx, "ib": b_idx, "a": a, "b": b,
            "both_valid": both_valid, "same": int(np.count_nonzero(both_valid & (a == b))),
            "different": int(np.count_nonzero(both_valid & (a != b))), "confusion": score}


def compare_map(pair, screen):
    matrix = np.zeros_like(screen["candidate_mask"], dtype=np.uint8)
    matrix[screen["candidate_mask"]] = 3
    coords = screen["coords"][pair["common"]]
    comparable = pair["both_valid"]
    codes = np.where(comparable, np.where(pair["a"] == pair["b"], 1, 2), 3)
    matrix[coords[:, 0], coords[:, 1]] = codes
    path = map_svg(matrix, PAIR_COLORS, "Pairwise agreement at each pixel in the analyzed block")
    names = {1: "Same labels", 2: "Different labels", 3: "Failed or partial", 0: "Outside screen"}
    swatches = "".join(f'<li><span class="swatch" style="background:{color}"></span>{names[key]}</li>'
                       for key, color in (PAIR_COLORS | {0: "#e1e9ed"}).items())
    return f'<figure><div class="map-viz">{path}</div><ul class="swatches">{swatches}</ul><figcaption>{html(pair["left"]["label"])} and {html(pair["right"]["label"])} at each coordinate. Row increases downward, column to the right.</figcaption></figure>'


def matched_metrics(pair, family):
    chosen = (pair["a"] == family) & (pair["b"] == family)
    ix, jx = pair["ia"][chosen], pair["ib"][chosen]
    a, b = pair["left"]["data"], pair["right"]["data"]
    prefix = f"g{family}_"
    summaries = []
    for field, title in SUMMARY_FIELDS.items():
        name = prefix + field
        if name not in a or name not in b:
            continue
        lhs, rhs = a[name][ix], b[name][jx]
        good = np.isfinite(lhs) & np.isfinite(rhs)
        if not np.any(good):
            continue
        left_split, right_split = (run["metadata"].get("fit_split") for run in (pair["left"], pair["right"]))
        if not field.startswith("heldout_") and left_split != right_split:
            continue
        delta = rhs[good] - lhs[good]
        absolute = np.abs(delta)
        summaries.append((title, len(delta), np.median(delta), np.median(absolute), np.quantile(absolute, .95)))
    for field, title in (("params", "Parameter estimate"), ("errors", "Parameter standard error")):
        name = prefix + field
        if name not in a or name not in b:
            continue
        lhs, rhs = a[name][ix], b[name][jx]
        names = pair["left"]["metadata"].get("parameter_names", {}).get(str(family), [])
        if lhs.shape != rhs.shape:
            continue
        for parameter, l_values, r_values in zip(names, lhs.T, rhs.T):
            good = np.isfinite(l_values) & np.isfinite(r_values)
            if not np.any(good):
                continue
            delta = r_values[good] - l_values[good]
            absolute = np.abs(delta)
            summaries.append((f"{title} · {parameter.replace('_', ' ')}", len(delta), np.median(delta),
                              np.median(absolute), np.quantile(absolute, .95)))
            if field == "errors":
                positive = good & (l_values > 0) & (r_values > 0)
                if np.any(positive):
                    change = r_values[positive] / l_values[positive] - 1
                    absolute = np.abs(change)
                    summaries.append((f"Fractional error change · {parameter.replace('_', ' ')}",
                                      len(change), np.median(change), np.median(absolute), np.quantile(absolute, .95)))
    name = prefix + "covariance"
    if name in a and name in b:
        lhs, rhs = a[name][ix], b[name][jx]
        good = np.isfinite(lhs).all(axis=(1, 2)) & np.isfinite(rhs).all(axis=(1, 2))
        if prefix + "covariance_valid" in a and prefix + "covariance_valid" in b:
            good &= a[prefix + "covariance_valid"][ix] & b[prefix + "covariance_valid"][jx]
        if np.any(good):
            delta = np.linalg.norm(rhs[good] - lhs[good], axis=(1, 2))
            base = np.linalg.norm(lhs[good], axis=(1, 2))
            summaries.append(("Covariance Frobenius distance", len(delta), None, np.median(delta), np.quantile(delta, .95)))
            contributes = base > 0
            if np.any(contributes):
                relative = delta[contributes] / base[contributes]
                summaries.append(("Relative covariance distance", len(relative), None, np.median(relative), np.quantile(relative, .95)))
            first_var = np.diagonal(lhs[good], axis1=1, axis2=2)
            second_var = np.diagonal(rhs[good], axis1=1, axis2=2)
            valid_std = ((first_var > 0) & (second_var > 0)).all(axis=1)
            if np.any(valid_std):
                first_std, second_std = np.sqrt(first_var[valid_std]), np.sqrt(second_var[valid_std])
                a_corr = lhs[good][valid_std] / (first_std[:, :, None] * first_std[:, None, :])
                b_corr = rhs[good][valid_std] / (second_std[:, :, None] * second_std[:, None, :])
                correlation_distance = np.linalg.norm(b_corr - a_corr, axis=(1, 2))
                summaries.append(("Correlation-matrix Frobenius distance", len(correlation_distance), None,
                                  np.median(correlation_distance), np.quantile(correlation_distance, .95)))
    return summaries


def confusion(pair):
    right = pair["right"]["label"]
    values = pair["confusion"]
    caption = html(f"Final labels · rows {pair['left']['label']}, columns {right}")
    columns = "".join(f'<th scope="col">{html(label(value))}</th>' for value in LABELS)
    rows = []
    for i, family in enumerate(LABELS):
        cells = [f'<th scope="row">{label(family)}</th>']
        for j, _ in enumerate(LABELS):
            css = "hit" if i == j and family else "miss" if values[i, j] else ""
            cells.append(f'<td class="{css}">{group(int(values[i, j]))}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-wrap"><table class="matrix"><caption>{caption}</caption><thead><tr><th scope="col">Model</th>{columns}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def selected_prediction(pair):
    results = []
    for role, indices, labels in (("left", "ia", "a"), ("right", "ib", "b")):
        arrays = pair[role]["data"]
        scores = np.full(len(pair[indices]), np.nan)
        for family in (1, 3, 5):
            name = f"g{family}_heldout_weighted_sse"
            if name in arrays:
                use = pair[labels] == family
                scores[use] = arrays[name][pair[indices][use]]
        results.append(scores)
    left, right = results
    valid = np.isfinite(left) & np.isfinite(right)
    if not valid.any():
        return ""
    x, y = left[valid], right[valid]
    margin = np.maximum(1e-10, .01 * np.minimum(x, y))
    right_wins = int(np.count_nonzero(y + margin < x))
    left_wins = int(np.count_nonzero(x + margin < y))
    total_change = float(y.sum() / x.sum() - 1) if x.sum() > 0 else None
    summary = table(("Shared held-out pixels", "First lower beyond margin", "Second lower beyond margin",
                     "Within margin", "Median Δ", "Change in summed SSE"),
                    [(group(len(x)), group(left_wins), group(right_wins), group(len(x) - left_wins - right_wins),
                      number(np.median(y - x)), fraction(total_change))],
                    caption="Within-acquisition prediction using each run’s selected family", numeric=range(1, 6))
    return summary + paragraph("A paired difference exceeds the margin when it is larger than 1% of the smaller SSE, with an absolute floor of 10⁻¹⁰.", css="note")


def pair_details(pair):
    left, right = pair["left"], pair["right"]
    compared = pair["same"] + pair["different"]
    title = html(f"{left['label']} and {right['label']} · {group(pair['different'])} different successful labels")
    report = [f"<details><summary>{title}</summary>", confusion(pair)]
    initial_left = left["data"]["initial_class"][pair["ia"]]
    initial_right = right["data"]["initial_class"][pair["ib"]]
    differs = pair["both_valid"] & (pair["a"] != pair["b"])
    after_selection = int(np.count_nonzero(differs & (initial_left == initial_right)))
    already = int(np.count_nonzero(differs & (initial_left != initial_right)))
    report.append(paragraph(f"{group(pair['same'])} of {group(compared)} coordinates with two successful fits had the same final label ({percent(pair['same'], compared)}). {group(int(len(pair['common'])) - compared)} common coordinates had a failed fit in at least one run.", css="note"))
    report.append(paragraph(f"Among the {group(pair['different'])} different successful labels, {group(already)} already differed at initial unweighted-SSE selection and {group(after_selection)} shared the initial label before final selection and review.", css="note"))
    report.append(selected_prediction(pair))
    for family in (1, 3, 5):
        rows = matched_metrics(pair, family)
        if rows:
            report.append(table(("Metric", "Paired pixels", "Median signed Δ", "Median |Δ|", "95th pct. |Δ|"),
                                ((title, group(n), number(signed), number(abs_med), number(tail))
                                 for title, n, signed, abs_med, tail in rows),
                                caption=f"{family}G matched labels", numeric=range(1, 5)))
    report.append(paragraph("Δ is the column run minus the row run. Fractional error change divides by the row run’s error. Relative covariance distance divides the Frobenius distance by the row run’s covariance norm. The correlation distance first normalizes each matrix by its own standard deviations and removes units. Covariance compares only valid finite matrices. Training SSE is paired on the same fit partition, and held-out SSE compares fits where both archived that score.", css="note"))
    report.append("</details>")
    return "".join(report)


def gpu_samples(path):
    import csv

    if not path.is_file():
        return {}
    with path.open(newline="") as stream:
        rows = [row for row in csv.reader(stream, skipinitialspace=True) if len(row) == 8]
    measurements = []
    for row in rows[1:]:
        try:
            measurements.append([float(row[index]) for index in (3, 5)])
        except ValueError:
            continue
    if not measurements:
        return {}
    values = np.asarray(measurements)
    return {"samples": len(values), "util_mean_pct": float(values[:, 0].mean()),
            "util_peak_pct": float(values[:, 0].max()), "used_peak_mib": float(values[:, 1].max())}


def resource_rows(stage, app, command, gpu, affinity=None):
    mib = 1024 ** 2
    allocator = app.get("cuda_allocator") or {}
    wall = (command or app).get("wall_seconds")
    cpu = command["user_seconds"] + command["system_seconds"] if command else app.get("cpu_seconds")
    utilisation = 100 * cpu / wall if cpu is not None and wall else None
    if affinity is None:
        affinity = app.get("cpu_affinity_count")
    largest_rss = command.get("max_rss_kib") / 1024 if command and command.get("max_rss_kib") is not None else None
    return (stage, number(wall), number(cpu), number(utilisation), group(affinity),
            number(app.get("process_tree_peak_pss_bytes") / mib if app.get("process_tree_peak_pss_bytes") is not None else None),
            number(app.get("process_tree_peak_rss_bytes") / mib if app.get("process_tree_peak_rss_bytes") is not None else None),
            number(largest_rss),
            number(allocator.get("max_allocated_bytes") / mib if allocator.get("max_allocated_bytes") is not None else None),
            number(allocator.get("max_reserved_bytes") / mib if allocator.get("max_reserved_bytes") is not None else None),
            number(gpu.get("used_peak_mib")), number(gpu.get("util_mean_pct")), number(gpu.get("util_peak_pct")), group(gpu.get("samples")))


def quick_resources(directory):
    for name in ("process-time.json", "preparation.time"):
        path = directory / name
        if path.is_file():
            return read_json(path)
    return None


def wall_chart(rows):
    pairs = [(row[0], float(row[1])) for row in rows if row[1] != "—"]
    if not pairs:
        return ""
    tallest = max(value for _, value in pairs) or 1
    axis_left, axis_width = 250, 385
    height = 37 + len(pairs) * 29
    content = [f'<svg class="chart" viewBox="0 0 720 {height}" role="img" aria-label="Elapsed seconds by stage and method" font-size="11">']
    for step in (0, .25, .50, .75, 1):
        x = axis_left + axis_width * step
        content.append(f'<path d="M{x},19V{height - 10}" stroke="#dde8ec"/><text x="{x}" y="14" text-anchor="middle">{number(tallest * step)} s</text>')
    for row, (title, value) in enumerate(pairs):
        y = 27 + row * 29
        length = value / tallest * axis_width
        abbreviated = title if len(title) <= 35 else title[:34] + "…"
        color = "#49788e" if title.startswith("Shared") else "#267470"
        content.append(f'<text x="10" y="{y + 13}"><title>{html(title)}</title>{html(abbreviated)}</text><rect x="{axis_left}" y="{y}" width="{length}" height="18" fill="{color}"/><text x="{axis_left + length + 7}" y="{y + 13}">{number(value)} s</text>')
    content.append("</svg>")
    return '<figure>' + "".join(content) + '<figcaption>Elapsed seconds. Compare round and scope in the fit-count table when judging speed.</figcaption></figure>'


def resources(prepared, meta, config, runs, output):
    common = meta.get("resources", {})
    figures = [resource_rows("Shared clipping, screen and histograms", common, quick_resources(prepared), {})]
    stages = []
    for stage, stats in common.get("stages", {}).items():
        stages.append(("Shared preparation", stage.replace("_", " "), number(stats.get("wall_seconds")),
                       number(stats.get("cpu_seconds"))))
    for stage, elapsed in meta.get("component_wall_seconds", {}).items():
        stages.append(("Preparation breakdown", stage.replace("_", " "), number(elapsed), "—"))
    if config.get("ingest_path"):
        ingest = Path(config["ingest_path"])
        figures.insert(0, resource_rows("Shared FITS tile ingest", {}, quick_resources(ingest), {}))
    gpu_links = []
    timing_links = []
    for run in runs:
        app = run["metadata"].get("resources", {})
        command = run.get("hardware", quick_resources(run["directory"]))
        gpu_file = run["directory"] / "nvidia-smi.csv"
        gpu = gpu_samples(gpu_file)
        cumulative = run["metadata"].get("cumulative_resources")
        name = f"{run['label']} · incremental" if cumulative else run["label"]
        figures.append(resource_rows(name, app, command, gpu))
        if cumulative:
            combined = dict(cumulative, cuda_allocator={
                "max_allocated_bytes": cumulative.get("cuda_max_allocated_bytes"),
                "max_reserved_bytes": cumulative.get("cuda_max_reserved_bytes"),
            })
            figures.append(resource_rows(f"{run['label']} · cumulative", combined, None, {}))
        timing_path = run.get("telemetry_path", run["directory"] / "process-time.json")
        if timing_path.is_file():
            timing_links.append(link(timing_path, output, run["label"]))
        if gpu_file.is_file() and gpu_file.stat().st_size:
            gpu_links.append(link(gpu_file, output, run["label"]))
        for stage, stats in app.get("stages", {}).items():
            stages.append((run["label"], stage.replace("_", " "), number(stats.get("wall_seconds")),
                           number(stats.get("cpu_seconds"))))
    headers = ("Stage or method", "Wall (s)", "CPU (s)", "CPU (%)", "CPUs granted", "Peak tree PSS (MiB)",
               "Peak tree RSS (MiB)", "Largest process RSS (MiB)", "Peak CUDA allocated (MiB)", "Peak CUDA reserved (MiB)",
               "Peak sampled GPU memory (MiB)", "Mean sampled GPU use (%)", "Peak sampled GPU use (%)", "GPU samples")
    report = [wall_chart(figures), table(headers, figures, numeric=range(1, len(headers)))]
    report.append(paragraph("CPU % treats one fully occupied logical CPU as 100%. Process CPU and wall use the outer command timer when available and application accounting otherwise. Peak tree memory is sampled from /proc on Linux. PSS apportions shared pages and RSS can count them in multiple processes. The outer timer also records the largest single-process RSS. CUDA allocator peaks are per process. NVIDIA-SMI samples measure device-wide use at roughly two-second intervals. Shared preprocessing runs once, independently of method.", css="note"))
    if any("cumulative_resources" in run["metadata"] for run in runs):
        report.append(paragraph("Round 2 incremental rows measure the extra refinement job. Cumulative rows sum both stages’ inner application wall and CPU time and use the larger memory peak from either stage.", css="note"))
    if stages:
        report.append('<details><summary>Stage timing breakdown</summary>' +
                      table(("Run", "Stage", "Wall (s)", "CPU (s)"), stages, numeric=(2, 3)) +
                      paragraph("Live child CPU can arrive in the application timing only after children exit. Shared preparation substage walls are nested in its overall elapsed time.", css="note") + "</details>")
    if timing_links:
        report.append('<p class="note">Process timer records. ' + ' · '.join(timing_links) + '</p>')
    if gpu_links:
        report.append('<p class="note">Raw GPU samples. ' + ' · '.join(gpu_links) + '</p>')
    return "".join(report)


def run_count_rows(runs, kind):
    for run in runs:
        values = run["data"][kind + "_class"]
        groups = integer_labels(values)
        cap = run["metadata"].get("fit_families", LABELS)
        yield (run["label"], run["round"], run["scope"], group(len(values)),
               *(group(groups[key]) if key == 0 or key in cap else "—" for key in LABELS))


def diagnostics_table(runs):
    rows = []
    for run in runs:
        for family, result in run["metadata"].get("diagnostics", {}).items():
            rows.append((run["label"], f"{family}G", group(result.get("score_finite")), group(result.get("converged")),
                         group(result.get("covariance_valid")), group(result.get("total_nfev")),
                         ", ".join(f"{key.replace('_', ' ')} {value:,}" for key, value in result.get("review_flag_counts", {}).items()),
                         ", ".join(f"{key} = {value:,}" for key, value in result.get("status_counts", {}).items())))
    if not rows:
        return ""
    return ("<details><summary>Optimizer and covariance diagnostics</summary>" +
            table(("Run", "Family", "Finite score", "Converged", "Valid covariance", "Total evaluations", "Review flags", "Solver statuses"),
                  rows, numeric=(2, 3, 4, 5)) +
            paragraph("These are counts of all family attempts. GPU convergence means its plateau criterion was met. A budget exit can still return a finite best-so-far fit. Solver status numbers and convergence tolerances are backend-specific. Covariance and identifiability are assessed separately.", css="note") +
            "</details>")


def run_settings(runs):
    rows = []
    for run in runs:
        metadata = run["metadata"]
        options = ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in metadata.get("backend_options", {}).items()
                            if isinstance(value, (int, float, bool)) or key in {"device", "dtype", "strategy"})
        families = ", ".join(label(family) for family in metadata.get("fit_families", []))
        rows.append((run["label"], families, metadata.get("fit_split", "—"), metadata.get("pixel_split", "—"),
                     metadata.get("review", "—"), group(metadata.get("workers")), group(metadata.get("batch_size")), options or "—"))
    headings = ("Run", "Families", "Fit frames", "Coordinate split", "Review", "CPU budget", "Batch size", "Solver settings")
    return "<details><summary>Run settings</summary>" + table(headings, rows, numeric=(5, 6)) + "</details>"


def refinement_details(runs, output):
    content = []
    for run in runs:
        metadata = run["metadata"]
        if not metadata.get("refinement_round"):
            continue
        path = run["directory"] / "trials.npz"
        evaluated = group(metadata.get("refinement_candidate_count"))
        scope = metadata.get("refinement_scope", "recorded")
        general = []
        for family, strategies in metadata["refinement_diagnostics"].items():
            for name, statistics in strategies.items():
                general.append((f"{family}G · {name}", group(statistics["attempted"]),
                                group(statistics["objective_improved_vs_baseline"]), group(statistics["extra_nfev"]),
                                ", ".join(f"{key} = {group(value)}" for key, value in statistics.get("status_counts", {}).items())))
        transitions = []
        for change, count in metadata["r1_to_r2_final_classes"].items():
            old, new = map(int, change.split("_to_"))
            transitions.append((label(old), label(new), group(count)))
        content.append(f'<details><summary>{html(run["label"])} production refinement</summary>')
        content.append(paragraph(f"The frozen policy examined {evaluated} coordinates in the {scope} scope. A candidate can receive no additional starts, one strategy, or both. The result archive holds every baseline coordinate with the accepted refinement where available."))
        content.append(table(("Family and strategy", "Attempts", "Raw objective improved", "Extra solver evaluations", "Statuses"),
                             general, numeric=(1, 2, 3)))
        content.append(table(("Baseline label", "Refined label", "Coordinates"), transitions, numeric=(2,)))
        content.append(f'<p class="note">{link(path, output, "All attempted refinement fits and covariances")}</p></details>')
    return "".join(content)


def fraction(value):
    return "—" if value is None else f"{value:.1%}"


def label_counts(mapping):
    return ", ".join(f"{label(int(key))} {group(value)}" for key, value in mapping.items())


def detection_chart(runs):
    results = [(name, result["rtn"]) for name, result in runs.items()]
    if not results:
        return ""
    colors = {"precision": "#25716e", "recall": "#a84f27"}
    x0, x_end = 210, 681
    height = 37 + len(results) * 40
    body = [f'<svg class="chart" viewBox="0 0 720 {height}" role="img" aria-label="Synthetic RTN precision and recall by method" font-size="11">']
    for step in (0, 25, 50, 75, 100):
        x = x0 + (x_end - x0) * step / 100
        body.append(f'<path d="M{x},19V{height - 10}" stroke="#dde8ec"/><text x="{x}" y="15" text-anchor="middle">{step}%</text>')
    for row, (title, scores) in enumerate(results):
        y = 23 + row * 40
        display_title = title if len(title) <= 28 else title[:27] + "…"
        body.append(f'<text x="12" y="{y + 18}"><title>{html(title)}</title>{html(display_title)}</text>')
        for line, (field, color) in enumerate(colors.items()):
            value = scores.get(field)
            if value is not None:
                body.append(f'<rect x="{x0}" y="{y + line * 14}" width="{(x_end - x0) * value}" height="12" fill="{color}"><title>{field.capitalize()} {fraction(value)}</title></rect>')
    body.append("</svg>")
    keys = "".join(f'<li><span class="swatch" style="background:{color}"></span>{field.capitalize()}</li>'
                   for field, color in colors.items())
    return '<figure>' + "".join(body) + f'<ul class="swatches">{keys}</ul><figcaption>RTN detection on the frozen controls using each method’s final mixture label and the shared AD screen.</figcaption></figure>'


def synthetic_section(evidence):
    binary = [("Shared AD screen", evidence.get("screen", {}).get("rtn_screening", {})),
              ("Temporal check only", evidence.get("temporal_only", {}))]
    rows = []
    clear_rows = []
    run_details = []
    clear_truth = {item["scenario"]: item for item in evidence.get("controls", [])
                   if item["scenario"] in {"quiet", "three_clear", "five_clear"}}
    for name, run in evidence["runs"].items():
        binary.extend(((f"{name} · marginal detection", run["rtn"]),
                       (f"{name} · mixtures with screen bypassed", run["rtn_if_screen_bypassed"]),
                       (f"{name} · temporally corroborated tier", run["rtn_with_temporal_support"])))
        rows.append((name, fraction(run["exact_order_accuracy"]),
                     *[label_counts(row["predicted"]) for row in run["confusion"]]))
        clear = run.get("clear_controls")
        if clear:
            order = f"{group(clear['exact_order_recovered'])} / {group(clear['count'])}"
            clear_rows.append((name, order, fraction(clear["rtn"]["precision"]), fraction(clear["rtn"]["recall"]),
                               fraction(clear["rtn_with_temporal_support"]["precision"]),
                               fraction(clear["rtn_with_temporal_support"]["recall"])))
        elif len(clear_truth) == 3:
            exact = positives = negatives = detected = 0
            for case in run["scenarios"]:
                known = clear_truth.get(case["scenario"])
                if known:
                    exact += case["predicted"].get(str(known["exact_order_target"]), 0)
                    if known["is_rtn"]:
                        positives += known["pixels"]
                        detected += case["rtn_detected"]
                    else:
                        negatives += case["rtn_detected"]
            total = sum(item["pixels"] for item in clear_truth.values())
            clear_rows.append((name, f"{group(exact)} / {group(total)}", percent(detected, detected + negatives),
                               percent(detected, positives), "—", "—"))
        shuffled = run["shuffled_pairs"]
        body = [paragraph(f"Identical-marginal shuffle controls gave the same fitted family in {group(shuffled['same_family'])} of {group(shuffled['count'])} pairs. The full screen-and-mixture rule flagged {group(shuffled['source_detected'])} original and {group(shuffled['shuffled_detected'])} shuffled traces. The separate temporal check flagged {group(shuffled['source_temporal_flags'])} original and {group(shuffled['shuffled_temporal_flags'])} shuffled traces.")]
        if run["parameter_recovery_when_correct_order"]:
            recovery = run["parameter_recovery_when_correct_order"]
            body.append(table(("Correct family", "Controls", "Median center MAE (ADU)", "Median occupancy MAE", "Median width |error| (ADU)"),
                              ((f"{family}G", group(row["evaluated"]), number(row["median_center_mae_adu"]),
                                number(row["median_occupancy_mae"]), number(row["median_sigma_abs_error_adu"]))
                               for family, row in recovery.items()), numeric=range(1, 5)))
            intervals = [(family, field, counts) for family, row in recovery.items()
                         for field, counts in row.get("interval_checks", {}).items()]
            if intervals:
                body.append(table(("Correct family", "Parameter", "Controls", "Truth within ±1.96 reported σ", "Coverage"),
                                  ((f"{family}G", field.replace("_", " "), group(values["evaluated"]),
                                    group(values["within_1_96_reported_sigma"]),
                                    percent(values["within_1_96_reported_sigma"], values["evaluated"]))
                                   for family, field, values in intervals), numeric=(2, 3, 4)))
        body.append(table(("Scenario", "Fitted labels", "Screened and flagged RTN"),
                          ((row["scenario"].replace("_", " "), label_counts(row["predicted"]), group(row["rtn_detected"]))
                           for row in run["scenarios"]), numeric=(2,)))
        run_details.append(f'<details><summary>{html(name)} controls by scenario</summary>{"".join(body)}</details>')
    summary = [paragraph(f"{group(evidence.get('control_count'))} frozen synthetic traces with known generating conditions. Marginal detection requires a shared AD rejection and a final 3G or 5G label. The temporally corroborated tier additionally requires independently observed evidence of persistent revisits. Precision and recall describe these designed controls.")]
    summary.append(detection_chart(evidence["runs"]))
    summary.append(table(("Detection rule", "TP", "FP", "TN", "FN", "Precision", "Recall", "Specificity"),
                         ((name, *(group(result.get(key)) for key in ("tp", "fp", "tn", "fn")),
                           *(fraction(result.get(key)) for key in ("precision", "recall", "specificity")))
                          for name, result in binary if result), numeric=range(1, 8)))
    summary.append(table(("Run", "Exact order accuracy", "True 1G → fit", "True 3G → fit", "True 5G → fit"), rows))
    if clear_rows:
        summary.append(table(("Run", "Exact orders", "Marginal precision", "Marginal recall",
                              "Corroborated precision", "Corroborated recall"), clear_rows,
                             caption="Quiet and clear 3G/5G controls", numeric=range(1, 6)))
    paired = evidence.get("paired_controls", [])
    if paired:
        rows = [(f"{row['first']} / {row['second']}", *(group(row[key]) for key in
                 ("changed_family", "exact_order_gained", "exact_order_lost", "true_rtn_detections_gained",
                  "true_rtn_detections_lost", "false_rtn_detections_gained", "false_rtn_detections_lost")))
                for row in paired]
        summary.append('<details><summary>Paired changes on the same labeled controls</summary>' +
                       table(("Pair", "Family changes", "Exact orders gained", "Exact orders lost",
                              "True detections gained", "True detections lost", "False detections gained",
                              "False detections lost"), rows, numeric=range(1, 8)) + '</details>')
    summary.extend(run_details)
    return "".join(summary)


def real_section(evidence):
    sections = []
    for pair in evidence.get("pairwise", []):
        disparate = [row for row in pair["label_pairs"] if row["first_label"] != row["second_label"]]
        flag_names = list(dict.fromkeys(flag for row in disparate for flag in row["flags"]))
        name = f"{pair['first']} and {pair['second']}"
        if flag_names:
            reason_rows = [(flag.replace("_", " "),
                            *(group(row["flags"].get(flag, 0)) for row in disparate)) for flag in flag_names]
            headings = ["Observed diagnostic", *(f"{label(row['first_label'])} → {label(row['second_label'])}" for row in disparate)]
            report = [table(headings, [("Label differences", *(group(row["count"]) for row in disparate)), *reason_rows],
                            numeric=range(1, len(headings)))]
        else:
            report = [paragraph("This pair had no different final labels on the compared coordinates.")]
        heldout = pair.get("final_family_heldout_weighted_sse", {})
        if heldout.get("pairs"):
            n = heldout["pairs"]
            left = heldout["first_lower_by_margin"]
            right = heldout["second_lower_by_margin"]
            report.append(paragraph(f"For within-acquisition prediction on {group(n)} paired out-of-fit frame sets, {pair['first']} had lower selected-family weighted SSE beyond the 1% margin in {group(left)} cases and {pair['second']} in {group(right)}. The remaining {group(n - left - right)} were within the stated margin."))
        costs = []
        for family, metrics in pair.get("same_family_comparison", {}).items():
            for key, title in (("training_weighted_sse", "Fitted frames"), ("heldout_weighted_sse", "Held-out frames")):
                record = metrics.get(key, {})
                if record.get("pairs"):
                    change = record.get("relative_change_in_sum")
                    costs.append((f"{family}G · {title}", group(record["pairs"]), group(record["first_lower_by_margin"]),
                                  group(record["second_lower_by_margin"]), number(record.get("first_sum")),
                                  number(record.get("second_sum")), fraction(change)))
        if costs:
            report.append(table(("Alternative and partition", "Finite pairs", "First lower beyond margin",
                                 "Second lower beyond margin", "First summed SSE", "Second summed SSE", "Change in sum"),
                                costs, caption="Same-family weighted SSE on common coordinates", numeric=range(1, 7)))
        report.append(paragraph("Diagnostic counts can overlap. A count measures how often that feature appeared among the different final labels.", css="note"))
        sections.append(f'<details><summary>{html(name)}</summary>{"".join(report)}</details>')
    sampled = evidence.get("temporal_sample", {})
    if sampled:
        order = sampled.get("chronology", {})
        intro = f"Trace ordering used {order.get('basis', 'the available frame order')}."
        if order.get("reason"):
            intro += " " + order["reason"].rstrip(".") + "."
        cadence = order.get("median_sampling_interval_seconds")
        if cadence is not None:
            intro += f" Median interval {number(cadence)} s. {group(order.get('gaps_excluded'))} gaps omitted from transition checks."
        temporal_checks = [item["evidence"] for item in sampled.get("examples", [])
                           if len(item["evidence"]["repeatable_peaks_adu"]) > 1]
        feasibility = [trace["agreement_threshold_reachable"] for trace in temporal_checks
                       if trace.get("agreement_threshold_reachable") is not None]
        relative_excess = [trace["agreement_excess_as_fraction_of_possible"] for trace in temporal_checks
                           if trace.get("agreement_excess_as_fraction_of_possible") is not None]
        ceiling_note = ""
        if feasibility:
            unreachable = int(len(feasibility) - sum(feasibility))
            ceiling_note = paragraph(f"The maximum possible excess adjacency agreement was below the absolute threshold in {group(unreachable)} of {group(len(feasibility))} sampled traces with multiple repeatable peaks, given their decoded state occupancies.", css="note")
        if relative_excess:
            ceiling_note += paragraph(f"The largest measured excess adjacency agreement used {fraction(max(relative_excess))} of the improvement possible above chance for the decoded occupancies.", css="note")
        rows = []
        for row in sampled.get("strata", []):
            classes = ", ".join(f"{name} {label(value)}" for name, value in row["families"].items())
            peaks = ", ".join(f"{value} peaks in {group(n)}" for value, n in row["repeatable_peak_counts"].items())
            rows.append((classes, group(row["population"]), group(row["sampled"]), peaks,
                         group(row["persistent_return_count"])))
        sections.append('<h4>Trace evidence by joint label</h4>' + paragraph(intro) + ceiling_note +
                        table(("Joint final labels", "Population", "Examined", "Peaks repeated in both halves", "Returning-state evidence"),
                              rows, numeric=(1, 2, 4)))
    return "".join(sections)


def refinement_validation(evidence):
    pair = evidence["comparison"]
    cohorts = {"All paired held-out coordinates": pair} | {
        key.replace("second_triggered", "any refinement triggered").replace("r2_", "").replace("_", " ").capitalize(): value
        for key, value in pair.get("refinement_cohorts", {}).items()
    }
    rows = []
    shapes = []
    for label_text, cohort in cohorts.items():
        loss = cohort["final_family_heldout_weighted_sse"]
        rows.append((label_text, group(loss["pairs"]), group(cohort["family_disagreements"]), group(loss.get("first_lower_by_margin")),
                     group(loss.get("second_lower_by_margin")), number(loss.get("first_sum")), number(loss.get("second_sum")),
                     fraction(loss.get("relative_change_in_sum"))))
        for family, metrics in cohort.get("same_family_heldout_weighted_sse", {}).items():
            if metrics["pairs"]:
                shapes.append((label_text, f"{family}G", group(metrics["pairs"]), group(metrics["first_lower_by_margin"]),
                               group(metrics["second_lower_by_margin"]), fraction(metrics.get("relative_change_in_sum"))))
    health = []
    for family, statistics in evidence.get("fit_health", {}).items():
        for stage, counts in statistics.items():
            health.append((f"{family}G · {stage}", *(group(counts[key]) for key in
                           ("nonconverged", "invalid_covariance", "coincident_shifts", "any_active_bound"))))
    blocks = [
        table(("Cohort", "Paired", "Label changes", "R1 wins >1%", "R2 wins >1%", "R1 summed SSE",
               "R2 summed SSE", "Change in sum"), rows, numeric=range(1, 8)),
        table(("Family and round", "Nonconverged", "Invalid covariance", "Coincident shifts", "At least one active bound"),
              health, numeric=range(1, 5)),
    ]
    if shapes:
        blocks.append('<details><summary>Held-out scores for the same family by refinement cohort</summary>' +
                      table(("Cohort", "Family", "Paired", "R1 wins >1%", "R2 wins >1%", "Change in sum"),
                            shapes, numeric=range(2, 6)) + '</details>')
    return "".join(blocks)


def evidence_section(config, base, output, sensor, coordinates):
    evidence_config = config.get("evidence", {})
    if not evidence_config:
        return paragraph("The accuracy audit for this block is pending."), {}
    chunks = []
    by_pixel = {}
    for key, entries in evidence_config.items():
        if isinstance(entries, str):
            entries = [entries]
        for entry in entries:
            item = {"path": entry} if isinstance(entry, str) else entry
            path = (base / item["path"]).resolve()
            evidence = read_json(path)
            if evidence["sensor"] != sensor:
                raise ValueError("An accuracy audit refers to a different camera")
            title = item.get("label", {"real": "Differences and real trace evidence", "synthetic": "Recovery on known controls"}.get(key, key))
            chunks.append(f"<h4>{html(title)}</h4>")
            if key == "real":
                chunks.append(real_section(evidence))
                temporal = evidence.get("temporal_sample", {})
                for example in temporal.get("examples", []):
                    index = example["candidate_index"]
                    if not (0 <= index < len(coordinates)) or coordinates[index].tolist() != example["yx"]:
                        raise ValueError("A real trace audit references a different candidate coordinate")
                    modes = {}
                    for method, result in example.get("fits", {}).items():
                        model = result["families"].get(str(result["final"]), {})
                        if "density_modes_adu" in model:
                            modes[method] = {"peaks": model["density_modes_adu"],
                                             "outside": model.get("density_modes_outside_observed_range")}
                    by_pixel.setdefault(index, []).append({
                        "title": title, "chronology": temporal.get("chronology", {}).get("verified", False),
                        "trace": example["evidence"], "fittedModes": modes,
                        "tiers": example.get("rtn_evidence_tier", {}),
                        "families": {method: values["final"] for method, values in example.get("fits", {}).items()},
                    })
            if key == "synthetic":
                chunks.append(synthetic_section(evidence))
            if key == "validation":
                chunks.append(refinement_validation(evidence))
            chunks.extend(paragraph(text, css="note") for text in evidence.get("limitations", []))
            raw = escape(json.dumps(evidence, indent=2, allow_nan=False), quote=False)
            chunks.append(f'<details><summary>Complete audit record</summary><p>{link(path, output, "Download audit JSON")}</p><pre><code>{raw}</code></pre></details>')
    return "".join(chunks), by_pixel


def explorer(sensor, has_all_hist):
    extra = " Histograms are available for pixels outside the screen." if has_all_hist else ""
    return f'''<section class="explorer" id="explorer-{sensor}" data-camera="{sensor}">
      <h3>Pixel explorer</h3>
      <p>Find a zero-based sensor or block coordinate, or browse the exact intersections and differences between two runs. Open any fit family for its coefficients, error estimates and covariance.{extra}</p>
      <button class="primary" type="button" data-load>Open {sensor.upper()} pixel data</button>
      <div class="controls" hidden>
        <form class="actions">
          <label>Coordinates<select data-space><option value="sensor">Sensor</option><option value="block">Block</option></select></label>
          <label>Row<input type="number" step="1" inputmode="numeric" required data-row></label>
          <label>Column<input type="number" step="1" inputmode="numeric" required data-col></label>
          <button type="submit" class="primary">Find pixel</button>
        </form>
        <div class="actions">
          <label>First run<select data-left></select></label>
          <label>Second run<select data-right></select></label>
          <label>Filter<select data-filter>
            <option value="all">All candidates</option><option value="different">Different statuses or labels</option>
            <option value="same">Same statuses or labels</option><option value="1">Both 1G</option>
            <option value="3">Both 3G</option><option value="5">Both 5G</option><option value="0">Both failed</option>
            <option value="partial">Partial coverage</option></select></label>
          <button type="button" data-export>Download matching coordinates</button>
        </div>
        <div data-records></div>
        <div class="actions"><button type="button" data-prev>Previous page</button><button type="button" data-next>Next page</button></div>
        <div class="actions">
          <label>Histogram samples<select data-partition><option value="counts">All frames</option><option value="train_counts">Training frames</option><option value="test_counts">Held-out frames</option></select></label>
          <label>Curves for selected pair<select data-family><option value="">Final labels</option><option value="1">1G alternatives</option><option value="3">3G alternatives</option><option value="5">5G alternatives</option></select></label>
        </div>
      </div>
      <p class="status" role="status" data-status></p>
      <div class="pixel-details" data-detail></div>
      <noscript><p>The local numerical archives provide these results when scripting is disabled.</p></noscript>
    </section>'''


def intended_pairs(config, runs):
    by_id = {run["id"]: run for run in runs}
    requested = config.get("pairs")
    if requested:
        return [(by_id[first], by_id[second]) for first, second in requested]
    primary = [run for run in runs if run["round"] == 1]
    else_runs = [run for run in runs if run["round"] != 1]
    pairs = list(combinations(primary, 2))
    pairs.extend((first, second) for first, second in combinations(else_runs, 2)
                 if first["round"] == second["round"] and first["scope"] == second["scope"])
    for run in else_runs:
        candidates = [first for first in primary if first["metadata"]["backend"] == run["metadata"]["backend"]]
        if candidates:
            pairs.append((candidates[0], run))
    return pairs


def archive_list(prepared, meta, config, runs, output):
    items = []
    for name, title in (("screen.npz", "Screening and coordinate arrays"), ("hist.npz", "Screened histograms and both frame partitions"),
                        ("all_hist.npz", "Full-block histograms"), ("metadata.json", "Shared preparation metadata")):
        path = prepared / name
        if path.is_file():
            items.append("<li>" + link(path, output, title) + "</li>")
    for key, title in (("ordered_frame_manifest", "Ordered frame manifest"), ("source_metadata", "FITS tile ingest metadata")):
        if meta.get(key) and (prepared / meta[key]).is_file():
            items.append("<li>" + link((prepared / meta[key]).resolve(), output, title) + "</li>")
    for run in runs:
        path = run["directory"]
        trials = " · " + link(path / "trials.npz", output, "attempted refinement arrays") if run["metadata"].get("trials_sha256") else ""
        items.append(f"<li>{html(run['label'])} · {link(path / 'fits.npz', output, 'fit arrays')} · {link(path / 'metadata.json', output, 'fit metadata')}{trials}</li>")
    for item in config.get("resolved_artifacts", []):
        if item["path"].is_file():
            items.append("<li>" + link(item["path"], output, item["label"]) + "</li>")
    return '<ul class="archive-links">' + "".join(items) + "</ul>"


def camera_section(config, base, output):
    sensor = config["id"]
    if sensor not in PAPER_COUNTS:
        raise ValueError("Report camera must be c4 or c5")
    prepared = (base / config["prepared"]).resolve()
    if config.get("ingest"):
        config["ingest_path"] = (base / config["ingest"]).resolve()
    config["resolved_artifacts"] = [{"path": (base / item["path"]).resolve(), "label": item["label"]}
                                    for item in config.get("artifacts", [])]
    meta = read_json(prepared / "metadata.json")
    if meta["sensor"] != sensor:
        raise ValueError("Prepared artifact and report camera differ")
    for name in ("screen.npz", "hist.npz", "all_hist.npz"):
        if digest(prepared / name) != meta["artifact_sha256"][name]:
            raise ValueError("Preparation metadata does not match the saved arrays")
    screen = archive(prepared / "screen.npz")
    hist = pack_hist(archive(prepared / "hist.npz"), len(screen["coords"]))
    height, width = screen["candidate_mask"].shape
    pixel_count = int(height * width)
    if meta["shape"][1:] != [height, width] or meta["candidate_count"] != len(screen["coords"]):
        raise ValueError("Preparation metadata does not match the screen arrays")
    all_path = prepared / "all_hist.npz"
    all_hist = pack_hist(archive(all_path), pixel_count) if all_path.is_file() else None
    prepared_digest = digest(prepared / "metadata.json")
    runs = [read_run(run, base, screen, prepared_digest, sensor) for run in config["runs"]]
    if not runs or len({run["id"] for run in runs}) != len(runs):
        raise ValueError("A camera requires uniquely named completed run artifacts")
    pairs = [compare_runs(first, second) for first, second in intended_pairs(config, runs)]
    show_pair = pairs[0] if pairs else None
    if config.get("default_pair"):
        a, b = config["default_pair"]
        show_pair = next((pair for pair in pairs if pair["left"]["id"] == a and pair["right"]["id"] == b), None)
        if show_pair is None:
            raise ValueError("The default pair must also be in the report's pair list")
    by_id = {run["id"]: pos for pos, run in enumerate(runs)}
    default_pair = [by_id[show_pair[key]["id"]] for key in ("left", "right")] if show_pair else [0, 0]
    content = [f'<section class="chapter" id="{sensor}" data-camera="{sensor}"><h2>{sensor.upper()} block</h2>']
    ri, ci = meta["origin"]
    frames = meta["frame_count"]
    screened = int(screen["candidate_mask"].sum())
    full = config.get("full_paper_input", (height, width) == (256, 256) and frames == (999 if sensor == "c4" else 10000))
    profile = "Paper acquisition block" if full else config.get("input_label", "Other input block")
    details = f"{profile}, {group(frames)} frames and {group(pixel_count)} pixels. Sensor rows [{ri},{ri + height}) and columns [{ci},{ci + width}), zero-based."
    content.append(paragraph(details))
    content.append(f'<nav class="navigation subnav" aria-label="{sensor.upper()} block contents"><a href="#{sensor}-labels">Fit counts</a><a href="#{sensor}-agreement">Agreement</a><a href="#{sensor}-accuracy">Accuracy evidence</a><a href="#{sensor}-resources">Timing and resources</a><a href="#explorer-{sensor}">Pixel explorer</a><a href="#{sensor}-archives">Data archives</a></nav>')
    for note in config.get("notes", []):
        content.append(paragraph(note))
    threshold = number(meta["ad_threshold"])
    ad_count = group(meta.get("ad_reject_count", screened))
    clip = "each pixel’s sample SD" if meta.get("clip_scale") == "pixel" else "the median sample SD across the block"
    content.append(f'<div class="summary-banner">{paragraph(f"{group(screened)} candidates ({percent(screened, pixel_count)} of the block). The shared screen found {ad_count} AD rejections at A² > {threshold}. Clipping used {number(meta.get('clip_multiplier'))} times {clip}. The screen used seed {meta['dither_seed']} and the fit used undithered one-ADU counts.")}</div>')
    heldout_coordinates = int(np.count_nonzero(screen["split"] == 1))
    heldout_frames = int(np.count_nonzero(screen["frame_test_mask"]))
    content.append(paragraph(f"The recorded split reserves {group(heldout_coordinates)} screened coordinates for coordinate-held-out runs. Within-acquisition frame prediction reserves {group(heldout_frames)} of {group(frames)} frames at each evaluated coordinate.", css="note"))
    if meta.get("ordered_frame_manifest_sha256"):
        first = html(meta["ordered_frame_manifest_sha256"])
        content.append(f'<p class="note">Ordered frame manifest SHA-256 <code>{first}</code></p>')
    if full:
        values = PAPER_COUNTS[sensor]
        content.append(paragraph(f"The manuscript reported {group(values[0])} frames, {group(values[1])} AD rejections, {group(values[2])} final 1G and {group(values[3])} final 3G" + (f" and {group(values[4])} final 5G." if values[4] else ". Its C4 model set ended at 3G.") + " These historical counts used the original procedure. The shared comparison uses the explicit rules described below.", css="note"))
        acquisition = {"c4": "0.01 s exposures at −10 °C", "c5": "5 s exposures at −20 °C"}[sensor]
        layout = (meta.get("overscan") or "The archive records the common tile input").rstrip(".")
        ordering = meta.get("frame_order", "recorded manifest order").rstrip(".")
        content.append(paragraph(f"Paper acquisition settings were {acquisition}. {layout}. Stored frames use {ordering}.", css="note"))
    content.append(f'<h3 id="{sensor}-labels">Fit counts</h3>')
    headings = ("Run", "Round", "Scope", "Evaluated", "1G", "3G", "5G", "Failed")
    content.append(table(headings, run_count_rows(runs, "final"), caption="Final labels after penalized selection and configured review", numeric=range(3, 8)))
    content.append(distribution_chart(runs))
    content.append("<details><summary>Initial and pre-review counts</summary>" +
                   table(headings, run_count_rows(runs, "initial"), caption="Initial labels by unweighted SSE", numeric=range(3, 8)) +
                   table(headings, run_count_rows(runs, "bic"), caption="Penalized labels before review", numeric=range(3, 8)) + "</details>")
    content.append(diagnostics_table(runs))
    content.append(run_settings(runs))
    content.append(refinement_details(runs, output))
    pilots = [read_pilot(item, base, output, screen, prepared_digest, runs, sensor)
              for item in config.get("pilots", [])]
    pilots.extend(read_residual_pilot(item, base, output, screen, prepared_digest, runs, sensor)
                  for item in config.get("residual_trials", []))
    if pilots:
        content.append("<h4>Development fitting trials</h4>")
        content.extend(markup for markup, _ in pilots)
    content.append(f'<h3 id="{sensor}-agreement">Coordinate agreement and fit differences</h3>')
    if show_pair is not None:
        maps = [compare_map(show_pair, screen)]
        for pair in pairs:
            later = pair["left"]["round"] == pair["right"]["round"] and pair["left"]["round"] > show_pair["left"]["round"]
            matching_runs = all(pair[key]["scope"] == show_pair[key]["scope"]
                                and pair[key]["metadata"]["backend"] == show_pair[key]["metadata"]["backend"]
                                for key in ("left", "right"))
            if later and matching_runs:
                maps.append(compare_map(pair, screen))
        fitting = ['<div class="maps">' + "".join(maps) + "</div>", "<div>"]
        rows = []
        for pair in pairs:
            valid = pair["same"] + pair["different"]
            rows.append((pair["left"]["label"] + " / " + pair["right"]["label"], group(len(pair["common"])),
                         group(pair["same"]), group(pair["different"]), group(len(pair["common"]) - valid),
                         percent(pair["same"], valid)))
        fitting.append(table(("Pair", "Common", "Same labels", "Different labels", "Failed in either", "Agreement among successful"),
                             rows, numeric=range(1, 6)))
        fitting.append(paragraph("Both successful fits are required to compare labels and uncertainties. The explorer lists all coordinate identities and supports separate failure filters.", css="note"))
        fitting.append('</div>')
        content.append('<div class="split">' + "".join(fitting) + '</div>')
        content.extend(pair_details(pair) for pair in pairs)
    else:
        content.append(paragraph("Only one completed run is shown for this block."))
    content.append(f'<h3 id="{sensor}-accuracy">Accuracy evidence</h3>')
    for note in config.get("findings", []):
        content.append(paragraph(note))
    for example in config.get("examples", []):
        row, col = (int(example[key]) for key in ("row", "col"))
        if not (ri <= row < ri + height and ci <= col < ci + width):
            raise ValueError("A featured example is outside its camera block")
        content.append(paragraph(example["text"]))
        content.append(f'<p><button class="pixel-link" type="button" data-example="{sensor}" data-row="{row}" data-col="{col}">Open pixel ({row}, {col})</button></p>')
    audit_markup, audited_pixels = evidence_section(config, base, output, sensor, screen["coords"])
    content.append(audit_markup)
    content.append(f'<h3 id="{sensor}-resources">Timing and resources</h3>')
    content.append(resources(prepared, meta, config, runs, output))
    content.append(explorer(sensor, all_hist is not None))
    content.append(f'<h3 id="{sensor}-archives">Numerical archives</h3>')
    content.append(archive_list(prepared, meta, config, runs, output))
    content.append(paragraph("For candidate i, histogram counts are counts[offsets[i]:offsets[i+1]], with centers left_center[i] + j × bin_width_adu. The full-block archive uses i = row × width + col. Read candidate_index in each fit archive to find the corresponding row of g1_*, g3_* or g5_*. The recorded parameter order, one shared width and implied center weight reproduce the curve. Use errors and covariance for the selected family or any retained alternative. The archive and the explorer preserve the same numerical arrays and missing-value states.", css="note"))
    if any("trials_sha256" in run["metadata"] for run in runs):
        content.append(paragraph("In a production trials archive, gN_residual_rows and gN_nested_rows index the corresponding consolidated fit rows. The matching family-and-strategy arrays store each attempt’s initial vectors, parameters, uncertainty and solver status in that order.", css="note"))
    content.append("</section>")
    payload = {
        "shape": [height, width], "origin": meta["origin"], "width": meta["bin_width_adu"],
        "coords": screen["coords"].tolist(), "sensorCoords": screen["sensor_coords"].tolist(),
        "ad": finite_list(screen["ad"]), "rms": finite_list(screen["rms"]),
        "clipped": screen["clipped_sample_count"].reshape(-1).tolist(), "split": screen["split"].tolist(),
        "hist": hist, "allHist": all_hist, "methods": pack_runs(runs), "default_pair": default_pair,
        "auditedPixels": audited_pixels, "pilots": [data for _, data in pilots if data is not None],
    }
    compact = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    packed = base64.b64encode(gzip.compress(compact, compresslevel=5, mtime=0))
    return "".join(content), packed


def methods_section(config):
    methods = config.get("methods", [])
    blocks = ['<section class="chapter" id="methods"><h2>Methods</h2>']
    blocks.append(paragraph("The methods share the input pixel traces, Anderson–Darling screen, candidate indices, model families, histogram bins, physical bounds and starting points. Preprocessing replaces observations past the clipping threshold with the median and then centers the trace. Uniform dither applies to the screen. Fits use original undithered bin counts. A candidate is a screened coordinate eligible for fitting.", css=""))
    blocks.append(paragraph("Each model is a unit-area density with a common fitted width. The 1G model has a center and width. The 3G model adds independent left and right weights at mirrored shifts. The 5G model uses two mirrored pairs with ordered shifts. Inner and outer weights move with their shifts, including the corresponding rows and columns of the covariance matrix. The original C4 comparison used 1G and 3G, and this experiment can also evaluate 5G.", css=""))
    blocks.append(paragraph("The shared objective is weighted least squares. For count c in a one-ADU bin and N samples, the target density is c/N and the bin uncertainty is √(c + 1)/N. Weighted SSE sums squared residuals divided by squared bin uncertainty. Unweighted SSE sums raw squared density residuals. The initial label minimizes unweighted SSE. The pre-review label minimizes χ² + k ln(nBins), an approximate BIC-style score with k fitted parameters. The final label is the smallest score among the alternatives admitted by the run’s review rule. Lower-order families win exact ties.", css=""))
    blocks.append(paragraph("The identifiability review excludes multi-Gaussian alternatives with invalid covariance or 5G shifts separated by less than one ADU. The paper-style review also tests standard errors against relative and global limits. The per-family flags and solver status are retained even when a family loses selection. A fitted mixture can have fewer resolved density modes than Gaussian components."))
    blocks.append(paragraph("Within-acquisition prediction fits training counts and evaluates fixed coefficients on held-out counts with that partition’s own totals and bin uncertainties. It is conditional on the AD screen, clipping and histogram grid prepared from the full trace. The frame split follows native acquisition-directory order. The physical temporal audit uses chronology independently verified against original FITS timestamps. Coordinate-held-out runs use the reserved pixel partition recorded by the shared screen."))
    blocks.append(paragraph("Fit parameter standard errors are square roots of the diagonal covariance. A full-rank fit reports (JᵀWJ)⁻¹, where W is the diagonal inverse variance implied by the stated histogram uncertainties. The calculation uses absolute weights with no reduced-χ² rescaling. Rank loss, nearly coincident shifts, active bounds and dependence can weaken uncertainty interpretation. A lower score or a finite matrix alone cannot establish that the components are physically resolved.", css=""))
    for entry in methods:
        blocks.append(f'<article class="method"><h3>{html(entry["label"])}</h3>')
        blocks.extend(paragraph(text) for text in entry["description"])
        blocks.append("</article>")
    for note in config.get("method_notes", []):
        blocks.append(paragraph(note))
    blocks.append("</section>")
    return "".join(blocks)


def rounds_section(config):
    rounds = config.get("rounds", [])
    fragments = ['<section class="chapter" id="rounds"><h2>Improvement rounds</h2>']
    if config.get("round_overview"):
        fragments.append(paragraph(config["round_overview"]))
    if rounds:
        fragments.append(table(("Round", "Change", "Evaluation", "Outcome"),
                               ((item["number"], item["change"], item["evaluation"], item["decision"]) for item in rounds)))
    else:
        fragments.append(paragraph("The round decision record is pending."))
    fragments.append("</section>")
    return "".join(fragments)


def render(config_path, output):
    config_path, output = config_path.resolve(), output.resolve()
    base = config_path.parent
    config = read_json(config_path)
    cameras = config["cameras"]
    camera_ids = [entry["id"] for entry in cameras]
    if len(set(camera_ids)) != len(camera_ids):
        raise ValueError("Camera identifiers must be unique")
    title = html(config.get("title", "Gaussian fits on the C4 and C5 paper blocks"))
    subtitle = config.get("subtitle", "Per-pixel agreement, fit uncertainty, optimizer performance and evidence for random telegraph noise")
    sections = "".join(f'<a href="#{html(camera)}">{html(camera.upper())} block</a>' for camera in camera_ids)
    replay_nav = '<a href="#replay">Replay</a>' if config.get("links") else ""
    css = (ASSETS / "report.css").read_text()
    javascript = (ASSETS / "report.js").read_text()
    output.parent.mkdir(parents=True, exist_ok=True)
    opening = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{css}</style></head>
    <body><header class="masthead"><div class="wrap"><h1>{title}</h1>{paragraph(subtitle)}<nav class="navigation" aria-label="Report contents">{sections}<a href="#methods">Methods</a><a href="#rounds">Improvement rounds</a>{replay_nav}</nav></div></header><main class="wrap">'''
    with atomic_file(output) as file:
        def write(value):
            file.write(value.encode())

        write(opening)
        if config.get("summary"):
            write('<section class="chapter" id="findings"><h2>Findings</h2>')
            for note in config["summary"]:
                write(paragraph(note))
            write("</section>")
        for camera in cameras:
            content, payload = camera_section(camera, base, output)
            write(content)
            write(f'<script type="application/octet-stream" id="data-{camera["id"]}">')
            file.write(payload)
            write("</script>")
            del content, payload
        write(methods_section(config))
        write(rounds_section(config))
        if config.get("links"):
            write('<section class="chapter" id="replay"><h2>Replay and verification</h2><ul class="archive-links">')
            for item in config["links"]:
                path = (base / item["path"]).resolve()
                if path.is_file():
                    write("<li>" + link(path, output, item["label"]) + "</li>")
            write("</ul></section>")
        write(f'</main><footer class="wrap">RTN comparison · zero-based row and column coordinates</footer><script>{javascript}</script></body></html>')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="JSON inventory of verified comparison artifacts and method notes")
    parser.add_argument("--output", required=True, type=Path, help="Output path for the local HTML report")
    args = parser.parse_args(argv)
    render(args.config, args.output)


if __name__ == "__main__":
    main()
