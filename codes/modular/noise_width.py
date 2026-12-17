"""Held-out sensitivity to allowing one Gaussian SD per component within a pixel."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from rtn.processing import public_ids

from .compare_data import digest, read_json
from .noise_audit import _load
from .noise_fit import ORDERS
from .noise_scores import _components, cdf, pdf

_SEED = 20261217
_LIMIT = 24
_BOUNDS = (.75, 80.)
_OPTIONS = dict(ftol=1e-12, gtol=1e-8, maxiter=100)


def _refit(x, train, test, params):
    """Keep saved means and weights fixed. Start separate SDs at the polished shared SD."""
    centers, weights = np.array(list(_components(params[None, :])))[:, :, 0].T
    if not _BOUNDS[0] <= params[1] <= _BOUNDS[1]:
        raise ValueError("Shared SD outside the study bounds")
    distance = np.abs(centers[:, None] - x)
    occupied = train > 0
    grid = distance[:, occupied]
    freq = train[occupied] / train.sum()

    def predict(d, sd):
        upper = (.5 - d) / sd[:, None]
        lower = (-.5 - d) / sd[:, None]
        return weights @ (cdf(upper, "gaussian") - cdf(lower, "gaussian")), upper, lower

    def objective(log_sd):
        prob, upper, lower = predict(grid, np.exp(log_sd))
        # Derivative of the reflected Gaussian bin integral with respect to log SD.
        jac = lower * pdf(lower, "gaussian") - upper * pdf(upper, "gaussian")
        safe = np.maximum(prob, 1e-300)
        grad = -weights * (jac @ np.where(prob > 1e-300, freq / safe, 0.))
        return float(-freq @ np.log(safe)), np.array([grad.sum()]) if len(log_sd) == 1 else grad

    def optimize(start):
        result = minimize(objective, np.log(start), method="L-BFGS-B", jac=True,
                          bounds=[np.log(_BOUNDS)] * len(start), options=_OPTIONS)
        lower, upper = np.log(_BOUNDS)
        feasible = np.all((lower <= result.x) & (result.x <= upper))
        if feasible and objective(result.x)[0] < objective(np.log(start))[0]:
            return np.exp(result.x), int(result.status)
        return start, int(result.status)

    saved = params[1:2]
    shared, shared_status = optimize(saved)
    separate, separate_status = optimize(np.repeat(shared, len(weights)))
    row = dict(centers=centers.tolist(), weights=weights.tolist(), saved_sd=float(saved[0]),
               shared_sd=float(shared[0]), separate_sd=separate.tolist(),
               shared_status=shared_status, separate_status=separate_status)
    observed = test / test.sum()
    for label, sd in (("saved", saved), ("shared", shared), ("separate", separate)):
        prob, _, _ = predict(distance, sd)
        loss = -np.log(np.maximum(prob, 1e-300))
        row[label + "_train_nll"] = float(freq @ loss[occupied])
        row[label + "_nll"] = float(observed @ loss)
        # 1 - overlap includes all predicted mass outside the recorded range.
        row[label + "_tv"] = float(1 - np.minimum(prob, observed).sum())
    return row


def _summarize(rows, eligible):
    record = dict(eligible=eligible, n=len(rows), samples=rows)
    if rows:
        for label in ("shared", "separate"):
            record[label + "_successes"] = sum(row[label + "_status"] == 0 for row in rows)
        for key in ("tv", "nll", "train_nll"):
            shared = np.array([row["shared_" + key] for row in rows])
            separate = np.array([row["separate_" + key] for row in rows])
            delta = separate - shared
            record["shared_" + key] = float(shared.mean())
            record["separate_" + key] = float(separate.mean())
            record[key + "_delta"] = float(delta.mean())
            record[key + "_wins"] = int((delta < -1e-12).sum())
            record[key + "_losses"] = int((delta > 1e-12).sum())
    return record


def check_widths(folder: Path) -> dict:
    """Sample training AD rejects by the lowest training BIC over saved 1/3/5/7G fits."""
    meta = read_json(folder / "study.json")
    ids = public_ids(meta)
    data = _load(folder / "inputs.npz", meta["inputs_sha256"], ids,
                 ("pixel", "reject", "train_reject", "left", "offsets", "train", "test"))
    pixel = data["pixel"]
    if np.any(pixel[1:] <= pixel[:-1]):
        raise ValueError("Expected ordered unique pixel IDs")
    mixed = np.flatnonzero(data["train_reject"] | data["reject"])
    frames = meta["train_frames"]
    fits, bic = {}, []
    for order in ORDERS:
        name = f"gaussian-{order}"
        saved = _load(folder / f"{name}.npz", meta["records"][name]["sha256"], ids,
                      ("pixel", "params", "status", "train_nll", "nll", "tv"))
        selected = np.arange(len(pixel)) if order == 1 else mixed
        count = 2 + 3 * (order // 2)
        if (not np.array_equal(saved["pixel"], pixel[selected])
                or saved["params"].shape != (len(selected), count)
                or saved["train_nll"].shape != selected.shape or not np.isfinite(saved["train_nll"]).all()):
            raise ValueError(f"Misaligned or invalid fit rows for {name}")
        loss = saved["train_nll"][mixed] if order == 1 else saved["train_nll"]
        bic.append(2 * frames * loss + count * np.log(frames))
        fits[order] = saved
    chosen = np.asarray(ORDERS)[np.argmin(bic, axis=0)]
    rng = np.random.default_rng(_SEED)
    records = {}
    for order in ORDERS[1:]:
        pool = np.flatnonzero(data["train_reject"][mixed] & (chosen == order))
        saved = fits[order]
        rows = []
        for j in rng.choice(pool, min(_LIMIT, len(pool)), replace=False):
            i = mixed[j]
            bins = slice(*data["offsets"][i:i + 2])
            train, test = data["train"][bins], data["test"][bins]
            if train.sum() != frames or test.sum() != meta["test_frames"]:
                raise ValueError("Histogram frame totals mismatch")
            x = data["left"][i] + np.arange(len(train))
            row = _refit(x, train, test, saved["params"][j])
            for key in ("train_nll", "nll", "tv"):
                if not np.isclose(row["saved_" + key], saved[key][j], atol=1e-10, rtol=0):
                    raise ValueError(f"Saved {key} mismatch in width comparison")
            row.update(pixel=int(pixel[i]), saved_status=int(saved["status"][j]))
            rows.append(row)
        records[str(order)] = _summarize(rows, len(pool))
    return dict(camera=meta["camera"], acquisition=meta["acquisition"], seed=_SEED,
                limit_per_order=_LIMIT, sd_bounds_adu=list(_BOUNDS), options=_OPTIONS,
                source=dict(**ids, commit=meta["commit"], inputs_sha256=meta["inputs_sha256"],
                            study_sha256=digest(folder / "study.json")), records=records)
