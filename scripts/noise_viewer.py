"""Build a self-contained pixel viewer from a full-frame fit bundle and its histograms."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from codes.modular.compare_data import PAPER_TILES, atomic_file, digest
from codes.modular.noise_fit import ORDERS
from codes.modular.noise_scores import KERNELS, cdf


PIXELS = 256 * 256
TABLE_RATE = 2048
PAPER_EXAMPLES = {"c4": (34, 162), "c5": (256, 396)}


def _metadata(bundle, histograms):
    source = json.loads(bundle["metadata"].item())
    meta = {key: source[key] for key in (
        "camera", "experiment_id", "job_id", "run_id", "commit", "frame_count", "all_hist_sha256",
    )}
    frames, origin = PAPER_TILES[meta["camera"]]
    if frames != meta["frame_count"] or digest(histograms) != meta["all_hist_sha256"]:
        raise ValueError("Histogram checksum or frame count differs from the study")
    acquisition = {key: source["acquisition"][key] for key in (
        "image_folder", "exposure_s", "measured_sensor_temperature_c", "cooler_setpoint_c",
        "temperature_coverage", "exposure_coverage",
    )}
    if Path(acquisition["image_folder"]).name != acquisition["image_folder"]:
        raise ValueError("Expected a shareable acquisition folder name")
    return dict(**meta, acquisition=acquisition, origin=origin, example=PAPER_EXAMPLES[meta["camera"]],
                table_rate=TABLE_RATE, kernels=KERNELS, orders=ORDERS)


def _arrays(bundle, hist, frames):
    """Keep row-major alignment. Higher orders index only frozen AD rejections."""
    labels = bundle["historical"]
    if labels.shape != (PIXELS,) or not np.isin(labels, (0, 1, 3, 5)).all():
        raise ValueError("Invalid historical classes")
    yield "historical", labels.astype("u1")
    for key, archive in (("median", bundle), ("left_center", hist)):
        values = archive[key]
        if values.shape != (PIXELS,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} grid")
        yield key, values.astype("<f8", copy=False)

    offsets, counts = hist["offsets"], hist["counts"]
    if (offsets.shape != (PIXELS + 1,) or offsets.dtype.kind not in "iu" or offsets[0] != 0
            or np.any(offsets[1:] <= offsets[:-1]) or counts.shape != (offsets[-1],)
            or counts.size >= 2**32 or counts.dtype.kind not in "iu" or np.any(counts < 0)
            or np.any(counts > frames)
            or np.any(np.add.reduceat(counts, offsets[:-1].astype(np.int64), dtype=np.int64) != frames)):
        raise ValueError("Expected contiguous histograms with all frames in every row")
    yield "offsets", offsets.astype("<u4")
    yield "counts", counts.astype("<u2")

    z = np.arange(50 * TABLE_RATE + 1) / TABLE_RATE
    for kernel in KERNELS:
        yield f"{kernel}_tail", cdf(-z, kernel).astype("<f8", copy=False)
        for order in ORDERS:
            key = f"{kernel}_{order}"
            fit = bundle[key]
            rows = PIXELS if order == 1 else np.count_nonzero(labels)
            width = 2 + 3 * (order // 2)
            if (fit.shape != (rows, width + 3) or not np.isfinite(fit).all()
                    or np.any(fit[:, 1] <= 0) or np.any(fit[:, 2:width] < 0)
                    or np.any((fit[:, 3:width:3] + fit[:, 4:width:3]).sum(axis=1) > 1 + 1e-12)
                    or np.any(fit[:, -3:-1] < 0) or np.any(fit[:, -2] > 1 + 1e-12)):
                raise ValueError(f"Invalid full-frame fits for {key}")
            yield key, fit.astype("<f8", copy=False)


def render(bundle_npz: Path, all_hist_npz: Path, out_html: Path):
    """Write the large private output atomically, one typed array at a time."""
    before, after = Path(__file__).with_suffix(".html").read_bytes().split(b"<!-- embedded data -->")
    with np.load(bundle_npz, allow_pickle=False) as bundle, np.load(all_hist_npz, allow_pickle=False) as hist:
        meta = _metadata(bundle, all_hist_npz)
        meta["bundle_sha256"] = digest(bundle_npz)
        encoded = json.dumps(meta, allow_nan=False).replace("<", "\\u003c")
        out_html.parent.mkdir(parents=True, exist_ok=True)
        with atomic_file(out_html) as output:
            output.write(before)
            output.write(f'<script type="application/json" id="metadata">{encoded}</script>\n'.encode())
            for key, values in _arrays(bundle, hist, meta["frame_count"]):
                output.write(f'<script type="application/octet-stream" id="{key}">'.encode())
                output.write(b64encode(np.ascontiguousarray(values)))
                output.write(b"</script>\n")
            output.write(after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_npz", type=Path)
    parser.add_argument("all_hist_npz", type=Path)
    parser.add_argument("out_html", type=Path)
    args = parser.parse_args()
    render(args.bundle_npz, args.all_hist_npz, args.out_html)


if __name__ == "__main__":
    main()
