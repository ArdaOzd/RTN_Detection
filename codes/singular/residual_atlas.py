"""Reconstruct selected paper-tile fits and their residuals without rerunning optimizers."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.special import ndtr

from .compare_data import digest, read_json
from .science_temporal import _repeatable_peaks, supported_peaks


STUDY = "solver-study-20261212"
METHODS = ("trf", "cpu", "lm", "varpro", "adam", "fused")
PARAMS = {1: 2, 3: 5, 5: 8}
LARGE, CHECK, CLOSE = "Large mismatch", "Inspect", "Close overlay"


def select(q, sse):
    """Cover both tails and retain a systematic sample of the rest, without duplicates."""
    if len(q) < 100 or q.shape != sse.shape or not np.isfinite(q + sse).all():
        raise ValueError("Expected at least 100 complete pairs of errors")
    order = np.argsort(q, kind="stable")
    total = np.argsort(sse, kind="stable")[::-1]
    worst = order[-10:][::-1]
    high = total[~np.isin(total, worst)][:10]
    others = order[~np.isin(order, np.r_[worst, high])]
    sample = others[np.rint(np.linspace(0, len(others) - 1, 80)).astype(int)][::-1]
    return np.r_[worst, high, sample], np.argsort(order[::-1]) + 1, np.argsort(total) + 1


def final(fit, name):
    labels = fit["final_class"]
    if not np.isin(labels, list(PARAMS)).all():
        raise ValueError("Unavailable final family")
    values = np.column_stack([fit[f"g{k}_{name}"] for k in PARAMS])
    return values[np.arange(len(labels)), (labels - 1) // 2]


def get_model(fit, index, x, counts):
    k = int(fit["final_class"][index])
    prefix = f"g{k}_"
    p = fit[prefix + "params"][index]
    side, center, shifts = p[:k - 1], p[k - 1], p[k:-1]
    weights = np.r_[1 - side.sum(), side]
    centers = center + np.r_[0, np.column_stack((-shifts, shifts)).ravel()]
    model = dict(family=k, sigma=float(p[-1]), centers=centers.tolist(), weights=weights.tolist(),
                 sse=float(fit[prefix+"weighted_sse"][index]), q=float(fit[prefix+"reduced_chi2"][index]),
                 bic=float(fit[prefix+"bic"][index]), converged=bool(fit[prefix+"converged"][index]),
                 bound=bool(fit[prefix+"active_bounds"][index].any()),
                 relative_warning=bool(fit[prefix+"review_flags"][index] & 4))
    residual = (counts - counts.sum() * density(model, x)) / np.sqrt(counts + 1.)
    sse = np.dot(residual, residual)
    np.testing.assert_allclose([sse, sse / (len(x) - PARAMS[k]), sse + PARAMS[k] * np.log(len(x))],
                               [model["sse"], model["q"], model["bic"]], rtol=2e-10, atol=1e-8)
    return model


def density(model, x):
    sigma = model["sigma"]
    z = (np.asarray(x)[:, None] - model["centers"]) / sigma
    return (np.exp(-.5 * z**2) * model["weights"]).sum(axis=1) / (np.sqrt(2 * np.pi) * sigma)


def resolved_modes(model, x):
    """Count substantial maxima of the total density in the measured interval."""
    grid = np.linspace(x[0] - .5, x[-1] + .5, len(x) * 20 + 1)
    y = density(model, grid)
    peaks, props = find_peaks(y, prominence=0)
    keep = (props["prominences"] >= .1 * y[peaks]) & (y[peaks] >= .005 * y.max())
    return grid[peaks[keep]].round(2).tolist()


def rate(q, largest, outside_pct):
    if q >= 2 or abs(largest) >= 5:
        return LARGE
    if q >= 1.5 or abs(largest) >= 4 or outside_pct >= 1:
        return CHECK
    return CLOSE


def diagnostics(x, counts, train, test, model):
    n = counts.sum()
    expected = n * density(model, x)
    residual = (counts - expected) / np.sqrt(counts + 1.)
    largest = np.argmax(abs(residual))
    edges = np.r_[x - .5, x[-1] + .5]
    cdf = (ndtr((edges[:, None] - model["centers"]) / model["sigma"]) * model["weights"]).sum(axis=1)
    outside = max(0., 1 - cdf[-1] + cdf[0])
    tv = .5 * (np.abs(counts / n - np.diff(cdf)).sum() + outside)
    peaks, first, second = [supported_peaks(np.repeat(x, values)) for values in (counts, train, test)]
    repeated = _repeatable_peaks(first, second)
    modes = resolved_modes(model, x)
    matched = len(_repeatable_peaks(repeated, np.asarray(modes)))
    split = [(sub - sub.sum() * expected / n) / np.sqrt(sub + 1.) for sub in (train, test)]

    # This window is chosen on the complete histogram and is purely descriptive.
    def window(values):
        return np.convolve(values / values.sum() - expected / n, np.ones(5), "valid")
    delta = window(counts)
    pos = np.argmax(abs(delta))
    a, b = window(train)[pos], window(test)[pos]
    return dict(max_residual=float(residual[largest]), max_x=float(x[largest]),
                max_count=int(counts[largest]), max_expected=float(expected[largest]),
                outside_pct=float(100 * outside), tv_pct=float(100 * tv), peaks=peaks.tolist(),
                repeatable=repeated.tolist(), modes=modes, matched_modes=matched,
                window_x=float(x[pos+2]), window_pp=float(100 * delta[pos]),
                train_pp=float(100 * a), test_pp=float(100 * b),
                lag_r=float(np.corrcoef(residual[:-1], residual[1:])[0, 1]),
                split_r=float(np.corrcoef(*split)[0, 1]),
                verdict=rate(model["q"], residual[largest], 100 * outside))


def spatial_scores(sensor, q):
    """Only edges for which both endpoints passed the original pixel screen."""
    origin = np.min(sensor, axis=0)
    ij = sensor - origin
    image = np.full(np.max(ij, axis=0) + 1, np.nan)
    image[tuple(ij.T)] = np.log(q)

    def edges(a, b):
        keep = np.isfinite(a) & np.isfinite(b)
        return dict(n=int(keep.sum()), r=float(np.corrcoef(a[keep], b[keep])[0, 1]))

    odd = (np.arange(len(image) - 1) + origin[0]) % 2 == 1
    return dict(odd_even=edges(image[:-1][odd], image[1:][odd]),
                even_odd=edges(image[:-1][~odd], image[1:][~odd]),
                horizontal=edges(image[:, :-1], image[:, 1:]))


def paired_extremes(records):
    def profile(row):
        fit = row["models"]["trf"]
        counts = np.asarray(row["counts"])
        x = row["left"] + np.arange(len(counts))
        y = (counts - counts.sum() * density(fit, x)) / np.sqrt(counts + 1.)
        return x - fit["centers"][0], y

    by_coord = {(r["row"], r["col"]): r for r in records if r["group"] != "range"}
    pairs = []
    for (i, j), a in sorted(by_coord.items()):
        b = by_coord.get((i + 1, j))
        if b is None:
            continue
        x1, y1 = profile(a)
        x2, y2 = profile(b)
        grid = np.arange(np.ceil(max(x1[0], x2[0])), np.floor(min(x1[-1], x2[-1])) + 1)
        r = np.corrcoef(np.interp(grid, x1, y1), np.interp(grid, x2, y2))[0, 1]
        pairs.append(dict(first=a["id"], second=b["id"], bins=len(grid), r=float(r)))
    return pairs


def note(row):
    model = row["models"]["trf"]
    k = model["family"]
    direction = "underpredicts" if row["max_residual"] > 0 else "overpredicts"
    message = [f'The fitted curve {direction} the bin at {row["max_x"]:+g} ADU '
               f'({row["max_count"]} observed, {row["max_expected"]:.1f} expected).']
    if row["outside_pct"] >= 1:
        message.append(f'{row["outside_pct"]:.1f}% of the model falls outside the scored bins.')
    if k > 1 and len(row["modes"]) < k:
        message.append(f'{k} components give {len(row["modes"])} distinct fitted '
                       + ('maximum.' if len(row["modes"]) == 1 else 'maxima.'))
    if row["matched_modes"] < max(len(row["repeatable"]), len(row["modes"])):
        message.append(f'Pairing the shared peaks with fitted maxima gives {row["matched_modes"]} '
                       f'one-to-one {"match" if row["matched_modes"] == 1 else "matches"} within 4 ADU.')
    if row["lag_r"] >= .5:
        message.append("Adjacent bins show a repeated pattern in the residuals.")
    if model["relative_warning"]:
        message.append("At least one non-center parameter has over 20% relative uncertainty.")
    if model["bound"]:
        message.append("At least one parameter is at a bound.")
    if abs(row["window_pp"]) >= 2:
        if row["test_pp"] * row["train_pp"] > 0:
            message.append("The largest five-bin deviation has the same sign in both subsets.")
        else:
            message.append("The largest five-bin deviation does not persist in both subsets.")
    return " ".join(message)


def read_camera(root, camera):
    prepared = root / "prepared" / camera
    meta = read_json(prepared / "metadata.json")
    prep_digest = digest(prepared / "metadata.json")
    for name in ("hist.npz", "screen.npz"):
        if digest(prepared / name) != meta["artifact_sha256"][name]:
            raise ValueError("Preparation checksum mismatch")
    with np.load(prepared / "hist.npz", allow_pickle=False) as data:
        hist = dict(data)
    with np.load(prepared / "screen.npz", allow_pickle=False) as data:
        coords, sensor, clipped = data["coords"], data["sensor_coords"], data["clipped_sample_count"]
    offsets = hist["offsets"]
    selected, records = None, []
    summary = {"population": len(coords), "frames": meta["frame_count"], "preparation": prep_digest, "fits": {}}
    checks = read_json(root / STUDY / "checks/refined.json")["cameras"][camera]["full"]["runs"]
    for method in METHODS:
        path = root / STUDY / "refined" / camera / method / "full"
        info = read_json(path / "metadata.json")
        sha = digest(path / "fits.npz")
        if (info["prepared_metadata_sha256"] != prep_digest or info["backend"] != method
                or info["fits_sha256"] != sha or sha != checks[method]["fits_sha256"]
                or checks[method]["status"] != "verified" or info["fit_split"] != "all"
                or info["refinement_round"] != 2 or info["review"] != "identifiable"):
            raise ValueError("Run differs from the verified full-block refinement")
        summary["fits"][method] = sha
        with np.load(path / "fits.npz", allow_pickle=False) as archive:
            for name, array in (("coords", coords), ("sensor_coords", sensor),
                                ("candidate_index", np.arange(len(coords)))):
                np.testing.assert_array_equal(archive[name], array)
            fields = ("params", "bic", "weighted_sse", "reduced_chi2", "active_bounds", "converged", "review_flags")
            fit = {name: archive[name] for name in ["final_class", *(f"g{k}_{key}" for k in PARAMS for key in fields)]}
        if method == "trf":
            q, sse = final(fit, "reduced_chi2"), final(fit, "weighted_sse")
            dof = np.diff(offsets) - np.array([PARAMS[k] for k in fit["final_class"]])
            np.testing.assert_allclose(sse / dof, q)
            selected, qr, sr = select(q, sse)
            summary.update(q_quantiles=np.percentile(q, [0, 25, 50, 75, 90, 95, 99, 100]).tolist(),
                           q_ge_2=int(np.sum(q >= 2)), q_ge_1_5=int(np.sum(q >= 1.5)),
                           spatial=spatial_scores(sensor, q),
                           sse_median=float(np.median(sse)), sse_max=float(sse.max()))
        for j, i in enumerate(selected):
            sl = slice(offsets[i], offsets[i + 1])
            counts = hist["counts"][sl]
            x = hist["left_center"][i] + np.arange(len(counts))
            model = get_model(fit, i, x, counts)
            if method == "trf":
                train, test = hist["train_counts"][sl], hist["test_counts"][sl]
                np.testing.assert_array_equal(counts, train + test)
                if counts.sum() != meta["frame_count"]:
                    raise ValueError("Lost histogram observations")
                record = dict(id=f"{camera.upper()}-{j+1:03d}", camera=camera.upper(), candidate=int(i),
                              row=int(sensor[i, 0]), col=int(sensor[i, 1]), population=len(coords),
                              group="normalized" if j < 10 else "total" if j < 20 else "range",
                              q_rank=int(qr[i]), sse_rank=int(sr[i]), left=float(x[0]), counts=counts.tolist(),
                              clipped=int(clipped[tuple(coords[i])]), models={},
                              **diagnostics(x, counts, train, test, model))
                records.append(record)
            records[j]["models"][method] = model
            available = [fit[f"g{k}_weighted_sse"][i] for k in PARAMS]
            row = records[j]
            row["best_raw_sse"] = float(np.nanmin([row.get("best_raw_sse", np.inf), *available]))
    for item in records:
        item["note"] = note(item)
        trf = item["models"]["trf"]
        x = item["left"] + np.arange(len(item["counts"]))
        item["max_solver_gap"] = float(max(np.max(abs(density(m, x) - density(trf, x)))
                                            for m in item["models"].values()) * sum(item["counts"]))
    summary["pairs"] = paired_extremes(records)
    return records, summary


def export(data, out):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for row in data["rows"]:
        fields = {k: v for k, v in row.items() if k not in ("models", "counts")}
        fields.update(bins=len(row["counts"]), frames=sum(row["counts"]))
        for key in ("repeatable", "peaks", "modes"):
            fields[key] = json.dumps(row[key])
        for method, model in row["models"].items():
            for key, value in model.items():
                fields[method + "_" + key] = json.dumps(value) if isinstance(value, list) else value
        records.append(fields)
    with (out / "pixels.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    (out / "residual-data.json").write_text(text)
    template = Path(__file__).with_name("residual_explorer.html")
    if template.exists():
        html = template.read_text()
        if html.count("__ATLAS_DATA__") != 1:
            raise ValueError("Expected one embedded data placeholder")
        (out / "explorer.html").write_text(html.replace("__ATLAS_DATA__", text.replace("<", r"\u003c")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/singular"))
    parser.add_argument("--out", type=Path, default=Path("results/singular/reports"))
    args = parser.parse_args()
    data = {"rows": [], "cameras": {}}
    for camera in ("c4", "c5"):
        records, summary = read_camera(args.root, camera)
        data["rows"].extend(records)
        data["cameras"][camera.upper()] = summary
    export(data, args.out)


if __name__ == "__main__":
    main()
