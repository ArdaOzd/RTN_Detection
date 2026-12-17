"""Local SLSQP sensitivity of saved noise fits, with exact binned probabilities."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from rtn.processing import public_ids

from .compare_data import digest, read_json
from .noise_fit import ORDERS
from .noise_scores import mass


_KERNELS = ("gaussian", "student30", "power18")
_SEED = 20261217
_OPTIONS = dict(ftol=1e-11, maxiter=80)


def _polish(x, train, test, params, kernel, camera):
    pairs = (len(params) - 2) // 3
    bounds = [(-5, 5), (0.75, 80)] + [(8, 50 if camera == "c4" else 100), (0, .33), (0, .33)] * pairs
    lower, upper = np.asarray(bounds).T
    side = np.array([False, False] + [False, True, True] * pairs)

    def feasible(p):
        if (not np.isfinite(p).all() or np.any(p < lower - 1e-10)
                or np.any(p > upper + 1e-10) or p[side].sum() > .9 + 1e-10):
            return None
        # Snap only roundoff at an active constraint back to its bound.
        p = np.clip(p, lower, upper)
        if p[side].sum() > .9:
            p[side] *= .9 / p[side].sum()
        return p

    start = feasible(params)
    if start is None:
        raise ValueError("Infeasible saved fit")
    occupied = train > 0
    grid = x[None, occupied]
    frequency = train[occupied] / train.sum()

    def loss(p):
        # SLSQP can probe outside its linear inequality during a line search.
        if p[side].sum() > 1:
            return 1e6
        prob = mass(grid, p[None, :], kernel)[0]
        return float(-frequency @ np.log(np.maximum(prob, 1e-300)))

    constraints = (dict(type="ineq", fun=lambda p: .9 - p[side].sum()),) if pairs else ()
    result = minimize(loss, start, method="SLSQP", bounds=bounds, constraints=constraints, options=_OPTIONS)
    candidate = feasible(result.x)
    before = loss(start)
    after = loss(candidate) if candidate is not None else np.inf
    accepted = bool(after < before)
    best = candidate if accepted else start
    # TV = 1 - overlap. Bins outside the histogram have zero empirical mass.
    prob = mass(np.vstack((x, x)), np.vstack((start, best)), kernel)
    tv = 1 - np.minimum(prob, test / test.sum()).sum(axis=1)
    return dict(slsqp_status=int(result.status), accepted=accepted,
                train_nll_before=before, train_nll_after=after if accepted else before,
                tv_before=float(tv[0]), tv_after=float(tv[1]))


def _summary(rows):
    if not rows:
        return {"n": 0}
    gain = [r["train_nll_before"] - r["train_nll_after"] for r in rows]
    delta = np.array([r["tv_after"] - r["tv_before"] for r in rows])
    return dict(n=len(rows), successes=sum(r["slsqp_status"] == 0 for r in rows),
                accepted=sum(r["accepted"] for r in rows),
                mean_train_nll_gain=float(np.mean(gain)), max_train_nll_gain=max(gain),
                mean_tv_delta=float(delta.mean()), mean_abs_tv_delta=float(np.abs(delta).mean()),
                max_abs_tv_delta=float(np.abs(delta).max()),
                abs_tv_delta_gt_1e_4=int(np.count_nonzero(np.abs(delta) > 1e-4)))


def _load(path, expected, ids, fields):
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        if any(archive[key].item() != value for key, value in ids.items()):
            raise ValueError(f"Source ID mismatch for {path.name}")
        return {key: archive[key] for key in fields}


def audit(folder: Path) -> dict:
    """Audit the same random training rejects across models, plus distinct flagged fits."""
    meta = read_json(folder / "study.json")
    camera = meta["camera"]
    if camera not in ("c4", "c5"):
        raise ValueError("Unknown camera")
    ids = public_ids(meta)
    data = _load(folder / "inputs.npz", meta["inputs_sha256"], ids,
                 ("pixel", "reject", "train_reject", "left", "offsets", "train", "test"))
    pixel = data["pixel"]
    if np.any(pixel[1:] <= pixel[:-1]):
        raise ValueError("Expected ordered unique pixel IDs")
    rng = np.random.default_rng(_SEED)
    rejects = np.flatnonzero(data["train_reject"])
    random = rng.choice(rejects, min(12, len(rejects)), replace=False)
    groups = {"random": [], "flagged": []}
    records = {}
    for order in ORDERS:
        selected = np.arange(len(pixel)) if order == 1 else np.flatnonzero(data["train_reject"] | data["reject"])
        for kernel in _KERNELS:
            name = f"{kernel}-{order}"
            sha = meta["records"][name]["sha256"]
            fits = _load(folder / f"{name}.npz", sha, ids, ("pixel", "params", "status", "train_nll", "tv"))
            if (not np.array_equal(fits["pixel"], pixel[selected])
                    or fits["params"].shape != (len(selected), 2 + 3 * (order // 2))
                    or any(fits[key].shape != selected.shape for key in ("status", "train_nll", "tv"))):
                raise ValueError(f"Misaligned fit rows for {name}")
            paired = np.searchsorted(selected, random)
            pool = np.setdiff1d(np.flatnonzero(fits["status"] < 0), paired)
            flagged = rng.choice(pool, min(4, len(pool)), replace=False)
            samples = []
            for j in np.r_[paired, flagged]:
                i = selected[j]
                bins = slice(*data["offsets"][i:i + 2])
                train, test = data["train"][bins], data["test"][bins]
                if train.sum() != meta["train_frames"] or test.sum() != meta["test_frames"]:
                    raise ValueError("Histogram frame totals mismatch")
                x = data["left"][i] + np.arange(len(train))
                row = _polish(x, train, test, fits["params"][j], kernel, camera)
                if not np.allclose([row["train_nll_before"], row["tv_before"]],
                                   [fits["train_nll"][j], fits["tv"][j]], atol=1e-10, rtol=0):
                    raise ValueError(f"Saved scores do not match sampled counts for {name}")
                row.update(pixel=int(pixel[i]), status=int(fits["status"][j]),
                           train_reject=bool(data["train_reject"][i]))
                samples.append(row)
            split = len(paired)
            groups["random"].extend(samples[:split])
            groups["flagged"].extend(samples[split:])
            records[name] = dict(sha256=sha, random=_summary(samples[:split]),
                                 flagged=_summary(samples[split:]), samples=samples)
    return dict(camera=camera, acquisition=meta["acquisition"], seed=_SEED, options=_OPTIONS,
                source=dict(**ids, commit=meta["commit"], inputs_sha256=meta["inputs_sha256"],
                            study_sha256=digest(folder / "study.json")),
                random_pixels=pixel[random].tolist(), records=records,
                summary={key: _summary(rows) for key, rows in groups.items()})
