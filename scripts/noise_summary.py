"""Audit the archived fits, compare held-out residuals and export compact paired evidence."""

import csv
import os
from pathlib import Path
import sys

from rtn.runtime import configure_native_environment

if __name__ == "__main__":
    configure_native_environment()

import numpy as np

from codes.modular.cluster import Config, JobParser
from codes.modular.compare_data import digest, read_json, save_json
from codes.modular.noise_audit import audit
from codes.modular.noise_width import check_widths
from codes.modular.noise_fit import ORDERS
from codes.modular.noise_scores import KERNELS, mass
from rtn.processing import public_ids
from rtn.tracking import require_submitted_revision, track

SEED = 13671
METRICS = ("tv", "nll", "sse")
LABEL = {"gaussian": "Gaussian", "student30": "Student t(30)", "student60": "Student t(60)",
         "student8": "Student t(8)", "logistic": "logistic", "power18": "power 1.8", "power22": "power 2.2"}


def verified(path, checksum, ids):
    if digest(path) != checksum:
        raise ValueError("Artifact hash mismatch")
    with np.load(path, allow_pickle=False) as archive:
        if any(archive[k].item() != v for k, v in ids.items()):
            raise ValueError("Fit identity mismatch")
        return {k: archive[k] for k in archive.files if k not in ids}


def choose(options):
    """Select by training criterion only. Break ties in favor of the first option."""
    index = np.argmin([o["criterion"] for o in options], axis=0)
    return {k: np.choose(index, [o[k] for o in options]) for k in options[0]}


def collect_models(folder, data, meta):
    ids = public_ids(meta)
    union = data["reject"] | data["train_reject"]
    n = len(union)
    models = {}
    train_n = meta["train_frames"]
    for kernel in KERNELS:
        fits = {}
        for order in ORDERS:
            name = f"{kernel}-{order}"
            record = meta["records"][name]
            saved = verified(folder / (name + ".npz"), record["sha256"], ids)
            idx = np.arange(n) if order == 1 else np.flatnonzero(union)
            params = saved["params"]
            if (not np.array_equal(saved["pixel"], idx) or len(idx) != record["rows"]
                    or params.shape != (len(idx), 2 + 3 * (order // 2)) or not np.isfinite(params).all()
                    or np.any(params[:, 1] <= 0) or np.any(params[:, 3::3] < 0) or np.any(params[:, 4::3] < 0)
                    or np.any((params[:, 3::3]+params[:, 4::3]).sum(axis=1) > .900000001)):
                raise ValueError("Invalid fit geometry or pixel alignment")
            fields = {}
            for k in (*METRICS, *("bayes_" + s for s in METRICS), "train_nll"):
                if not np.isfinite(saved[k]).all() or np.any(saved[k] < 0):
                    raise ValueError("Invalid residuals")
                fields[k] = np.full(n, np.nan)
                fields[k][idx] = saved[k]
            fields["criterion"] = 2 * train_n * fields["train_nll"] + params.shape[1] * np.log(train_n)
            fields["criterion"][~np.isfinite(fields["criterion"])] = np.inf
            fields["order"] = np.full(n, order)
            fields["limited"] = np.zeros(n, bool)
            fields["limited"][idx] = saved["status"] < 0
            fields["distinct"] = np.ones(n, bool)
            if order > 1:
                fields["distinct"][idx] = ((np.diff(params[:, 2::3], axis=1) >= 1).all(axis=1)
                                           & (params[:, 3::3] >= .01).all(axis=1)
                                           & (params[:, 4::3] >= .01).all(axis=1))
                if (fields["train_nll"][idx] > fits[str(order-2)]["train_nll"][idx] + 1e-6).any():
                    raise ValueError("Nested training comparison failed")
            fits[str(order)] = fields
        fits["bic5"] = choose([fits[str(k)] for k in ORDERS[:3]])
        fits["bic7"] = choose([fits[str(k)] for k in ORDERS])
        models[kernel] = fits
    # Same per-pixel decision across the fixed shape grid, without consulting test errors.
    models["adaptive"] = {key: choose([models[k][key] for k in KERNELS]) for key in models["gaussian"]}
    return models


def contrast(test, base, mask, weights, prefix=""):
    """Return differences as test minus baseline. Negative errors favor the test."""
    p = np.flatnonzero(mask)
    block = np.minimum((p//256 + 1)//16, 15)*16 + p%256//16
    exposure = weights @ np.bincount(block, minlength=256)
    result = dict(n=len(p), limited=int(test["limited"][p].sum()), distinct=int(test["distinct"][p].sum()))
    for k in ORDERS:
        result[f"k{k}"] = int((test["order"][p] == k).sum())
    for key in METRICS:
        values = test[prefix + key][p]
        delta = values - base[key][p]
        result[key] = float(values.mean())
        result[key + "_delta"] = float(delta.mean())
        if key == "tv":
            sampled = weights @ np.bincount(block, weights=delta, minlength=256)
            interval = np.quantile(sampled[exposure > 0] / exposure[exposure > 0], [.025, .975])
            stable = ~(test["limited"][p] | base["limited"][p])
            result.update(tv_median=float(np.median(values)), tv_p95=float(np.quantile(values, .95)),
                          wins=int((delta < -1e-12).sum()), losses=int((delta > 1e-12).sum()),
                          ci_low=float(interval[0]), ci_high=float(interval[1]), stable_n=int(stable.sum()),
                          stable_delta=float(delta[stable].mean()) if stable.any() else None)
    return result


def compare_groups(data, models, source, *, descriptive=False):
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(256, np.full(256, 1/256), size=2000).astype(float)
    ref = models["gaussian"]
    training = data["train_reject"]
    groups = {"train-pass": ~training, "full-pass": ~data["reject"],
              "train-reject": training, "full-reject": data["reject"],
              **{f"prior-{k}G": data["historical"] == k for k in (1, 3, 5)}}
    for group, mask in groups.items():
        if not mask.any() or (descriptive and group.startswith("train-")):
            continue
        for order in (["1"] if group.endswith("pass") else ref.keys()):
            for kernel, fits in models.items():
                for prefix in (("",) if descriptive else ("", "bayes_")):
                    yield dict(**source, cohort=group, order=order, kernel=kernel,
                               prediction="eb" if prefix else "fit", reference="gaussian-" + order,
                               **contrast(fits[order], ref[order], mask, weights, prefix))
    if descriptive:
        return
    for kernel, fits in models.items():
        chosen = fits["bic7"]["order"] == 7
        for group, mask in (("train-reject", training), ("full-reject", data["reject"]),
                            ("selected-seven", training & chosen),
                            ("supported-seven", training & chosen & fits["bic7"]["distinct"])):
            if mask.any():
                yield dict(**source, cohort=group, order="bic7", kernel=kernel, prediction="fit",
                           reference=kernel+"-bic5-within", **contrast(fits["bic7"], fits["bic5"], mask, weights))


def examples(folder, data, models, meta, source):
    cam = meta["camera"]
    first = 34*256 + 162 if cam == "c4" else 140
    difficult = 171*256+61 if cam == "c4" else 5*256+245
    ref = models["gaussian"]
    gain = ref["bic5"]["criterion"]-ref["bic7"]["criterion"]
    best = int(np.argmax(np.where(data["train_reject"], gain, -np.inf)))
    if best in (first, first+1, difficult):
        gain[best] = -np.inf
        best = int(np.argmax(np.where(data["train_reject"], gain, -np.inf)))
    rows = []
    for pixel in (first+1, first, difficult, best):
        bins = slice(*data["offsets"][pixel:pixel+2])
        test = data["test"][bins]
        x = data["left"][pixel] + np.arange(len(test))
        preds = []
        comparisons = [("gaussian", "bic7"), ("student30", "bic7"), ("student60", "bic7")]
        if pixel == best:
            comparisons = [("gaussian", "bic5"), ("gaussian", "7"), ("student30", "7")]
        for kernel, rule in comparisons:
            fit = models[kernel][rule]
            k = fit["order"][pixel]
            with np.load(folder / f"{kernel}-{k}.npz") as archive:
                i = np.searchsorted(archive["pixel"], pixel)
                if archive["pixel"][i] != pixel:
                    raise ValueError("Example does not have requested fit")
                p = archive["params"][i:i+1]
            y = mass(x[None], p, kernel)[0]
            tv = float(1 - np.minimum(y, test/test.sum()).sum())
            if abs(tv - fit["tv"][pixel]) > 1e-10:
                raise ValueError("Independent TV readback mismatch")
            preds.append(dict(label=f"{k} {LABEL[kernel]}", expected=(test.sum()*y).tolist(),
                              tv=tv, params=p[0].tolist()))
        rows.append(dict(row=pixel//256+meta["origin"][0], col=pixel%256+meta["origin"][1],
                         x=x.tolist(), observed=test.tolist(), models=preds,
                         train_reject=bool(data["train_reject"][pixel]), historical=int(data["historical"][pixel])))
    return dict(**source, acquisition=meta["acquisition"], examples=rows)


def write_scores(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe(folder, out, ids):
    meta = read_json(folder / "study.json")
    if (meta["experiment_id"] != ids["experiment_id"] or meta["job_id"] != folder.parent.name
            or meta["cohort"] != "all-frames" or digest(folder / "bundle.npz") != meta["bundle_sha256"]):
        raise ValueError("Wrong descriptive study")
    data = verified(folder / "inputs.npz", meta["inputs_sha256"], public_ids(meta))
    if (not np.array_equal(data["pixel"], np.arange(65536))
            or not np.array_equal(data["train"], data["test"])
            or not np.all(np.add.reduceat(data["train"], data["offsets"][:-1]) == meta["frame_count"])):
        raise ValueError("Invalid all-frame counts")
    models = collect_models(folder, data, meta)
    source = dict(**ids, camera=meta["camera"], fit_job_id=meta["job_id"], fit_run_id=meta["run_id"])
    rows = list(compare_groups(data, models, source, descriptive=True))
    write_scores(out / "descriptive.csv", rows)
    return meta


def summarize(folder, out, ids):
    meta = read_json(folder / "study.json")
    if meta["experiment_id"] != ids["experiment_id"] or meta["job_id"] != folder.parent.name or meta["pilot"]:
        raise ValueError("Require the full study under its original job ID")
    public = dict(**ids, camera=meta["camera"], fit_job_id=meta["job_id"], fit_run_id=meta["run_id"])
    data = verified(folder / "inputs.npz", meta["inputs_sha256"], public_ids(meta))
    if not np.array_equal(data["pixel"], np.arange(65536)):
        raise ValueError("Missing or duplicate tile pixels")
    for field in ("train", "test"):
        if not (np.add.reduceat(data[field], data["offsets"][:-1]) == meta[field + "_frames"]).all():
            raise ValueError("Frame totals differ")
    models = collect_models(folder, data, meta)
    rows = list(compare_groups(data, models, public))
    write_scores(out / "scores.csv", rows)
    save_json(out / "widths.json", dict(**ids, **check_widths(folder)))
    save_json(out / "examples.json", examples(folder, data, models, meta, public))
    ancillary = audit(folder)
    save_json(out / "audit.json", dict(**ids, **ancillary))
    checks = dict(**public, cross_screen=np.bincount(data["reject"].astype(int)*2+data["train_reject"],
                  minlength=4).tolist(), bootstrap_seed=SEED, acquisition=meta["acquisition"],
                  fit_commit=meta["commit"], input_sha256=meta["inputs_sha256"], records=len(rows),
                  artifacts={name: digest(out/name) for name in ("scores.csv", "descriptive.csv", "examples.json", "audit.json", "widths.json")})
    save_json(out / "checks.json", checks)


def main():
    parser = JobParser(description=__doc__)
    parser.add_argument("fit_job")
    parser.add_argument("descriptive_job")
    parser.add_argument("camera", choices=("c4", "c5"))
    args = parser.parse_args()
    config = Config.load()
    config.require_allocation(scheduled=True)
    job = os.environ["RTN_JOB_ID"]
    folder = config.result_path(Path(args.fit_job) / args.camera)
    out = config.result_path(Path(job) / args.camera)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with track("noise-verify", "Check fit archives and held out scores then audit sensitivity with SLSQP.",
               output=out, config=config, workers=1, threads_per_worker=1, camera=args.camera,
               cpus=1, gpus=0, images_read=0, blocks=1, pixels=65536, method="paired-check",
               frames=999 if args.camera == "c4" else 10000, submitted_commit=os.environ["RTN_SUBMITTED_COMMIT"]) as row:
        require_submitted_revision(row)
        descriptive = describe(config.result_path(Path(args.descriptive_job) / args.camera), out, public_ids(row))
        held = read_json(folder / "study.json")
        if (held["cohort"] != "holdout" or held["camera"] != args.camera
                or any(held[k] != descriptive[k] for k in ("commit", "raw_sha256", "camera", "screen_sha256"))):
            raise ValueError("The fit runs do not match")
        summarize(folder, out, public_ids(row))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        for entry in traceback.extract_tb(exc.__traceback__):
            print(Path(entry.filename).name, entry.lineno, entry.name, file=sys.stderr)
        sys.exit(f"Noise summary failed ({type(exc).__name__})")
