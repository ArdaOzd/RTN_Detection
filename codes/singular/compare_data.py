"""Build the common screening and histogram inputs from an ordered raw tile."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from rtn.screen import screen_traces

from .stage_resources import Resources


PAPER_TILES = {"c4": (999, (0, 0)), "c5": (10000, (256, 256))}
BIN_WIDTH_ADU = 1.0
CLIP_MULTIPLIER = 10.0


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


@contextmanager
def atomic_file(path):
    with NamedTemporaryFile(mode="wb", prefix=f".{path.stem}-", dir=path.parent, delete=False) as file:
        staging = Path(file.name)
        try:
            yield file
            file.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def save_json(path, data):
    with atomic_file(path) as file:
        file.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def save_npz(path, arrays, *, compressed=True):
    with atomic_file(path) as file:
        write = np.savez_compressed if compressed else np.savez
        write(file, **arrays)


def relative(path, out):
    return os.path.relpath(path.absolute(), out.absolute()) if path is not None else None


def frame_holdout(length):
    """Keep contiguous test blocks spread through the saved frame order."""
    test = np.zeros(length, dtype=bool)
    bounds = np.linspace(0, length, min(5, max(1, length // 5)) + 1, dtype=int)
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        test[stop - max(1, (stop - start) // 5):stop] = True
    return test


def make_histogram(trace, holdout=None):
    """Keep every observation in 1 ADU bins anchored on the minimum."""
    left_center = np.min(trace)
    length = max(1, int(np.ceil(np.max(trace) - left_center + 0.5)))
    if length > 65_536:
        raise ValueError("Histogram exceeds 65,536 one-ADU bins")
    indexes = np.floor(trace - left_center + 0.5).astype(np.intp)
    # The rightmost edge is inclusive. Every other upper edge goes to the next bin.
    np.minimum(indexes, length - 1, out=indexes)
    counts = np.bincount(indexes, minlength=length).astype(np.uint32)
    test = np.bincount(indexes[holdout], minlength=length).astype(np.uint32) if holdout is not None else None
    return left_center, counts, test


def pack_histograms(left_center, counts):
    lengths = np.fromiter((len(row) for row in counts), dtype=np.int64, count=len(counts))
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    packed = np.concatenate(counts) if counts else np.empty(0, dtype=np.uint32)
    return dict(left_center=np.asarray(left_center, dtype=np.float64), offsets=offsets, counts=packed)


def prepare(raw, sensor, out, *, frame_manifest=None, source_metadata=None, dither_seed=314159,
            split_seed=20261211, clip_scale="pixel", block_pixels=256, force_all=False,
            allow_nonpaper=False):
    """Prepare a validated paper tile and retain reconstructable traces and grids."""
    raw, out = Path(raw), Path(out)
    frame_manifest = Path(frame_manifest) if frame_manifest is not None else None
    source_metadata = Path(source_metadata) if source_metadata is not None else None
    if sensor not in PAPER_TILES or clip_scale not in {"pixel", "tile"} or block_pixels < 1:
        raise ValueError("Choose a supported sensor and clip scale and a positive block size")
    input_details = read_json(source_metadata) if source_metadata else {}
    out.mkdir(parents=True, exist_ok=True)
    metadata_path = out / "metadata.json"
    if metadata_path.exists():
        raise FileExistsError("Prepared output already has a completion record")

    with Resources() as usage:
        stack = np.load(raw, mmap_mode="r", allow_pickle=False)
        if stack.ndim != 3 or min(stack.shape) < 1 or stack.shape[0] < 2:
            raise ValueError("Raw stack must have shape (frames, rows, columns) with at least two frames")
        if stack.dtype.kind not in "iuf" or not stack.flags.c_contiguous:
            raise ValueError("Raw stack must be C-order with real numerical values")
        n_frames, height, width = stack.shape
        expected, paper_origin = PAPER_TILES[sensor]
        if not allow_nonpaper and (stack.shape != (expected, 256, 256) or frame_manifest is None):
            raise ValueError("Paper input requires the complete 256 by 256 stack and an ordered frame manifest")
        if input_details and (
            input_details.get("sensor") != sensor
            or input_details.get("shape_fyx") != list(stack.shape)
            or input_details.get("dtype") != stack.dtype.str
            or input_details.get("active_origin_yx") != list(paper_origin)
        ):
            raise ValueError("Ingest metadata does not match the requested raw stack")
        origin = np.asarray((0, 0) if allow_nonpaper and not input_details else paper_origin, dtype=np.int32)
        frames_sha = digest(frame_manifest) if frame_manifest else None
        raw_sha = digest(raw)
        if frame_manifest is not None:
            with frame_manifest.open() as stream:
                if sum(bool(line.strip()) for line in stream) != n_frames:
                    raise ValueError("Ordered manifest frame count does not match the raw stack")
        if input_details and (raw_sha != input_details.get("raw_npy_sha256") or
                              frames_sha != input_details.get("frames_sha256")):
            raise ValueError("Ingest digest does not match the raw stack or ordered frame manifest")
        usage.mark("verify_inputs")

        n_pixels = height * width
        flat = stack.reshape(n_frames, n_pixels)
        frame_test = frame_holdout(n_frames)
        rng = np.random.Generator(np.random.PCG64(dither_seed))
        stats = {name: np.empty(n_pixels, dtype=np.float64) for name in
                 ("ad", "median", "rms", "centered_rms", "centered_median")}
        validity = np.zeros(n_pixels, dtype=bool)
        clip_count = np.zeros(n_pixels, dtype=np.uint32)
        ad = stats["ad"]
        median = stats["median"]
        rms = stats["rms"]
        times = {}
        # A global historical C4 width requires a separate statistics pass.
        tile_width = None
        if clip_scale == "tile":
            for start in range(0, n_pixels, block_pixels):
                section = slice(start, start + block_pixels)
                block = np.ascontiguousarray(flat[:, section].T, dtype=np.float64)
                rms[section] = block.std(axis=1, ddof=1)
            finite_rms = rms[np.isfinite(rms)]
            if not len(finite_rms):
                raise ValueError("The tile contains no finite pixel variance")
            tile_width = CLIP_MULTIPLIER * np.median(finite_rms)
            usage.mark("tile_scale")

        all_counts, candidate_counts, test_counts = [], [], []
        all_left, candidate_left = [], []
        ad_mask = np.zeros(n_pixels, dtype=bool)
        candidate_mask = np.zeros(n_pixels, dtype=bool)
        from time import perf_counter
        for start in range(0, n_pixels, block_pixels):
            t = perf_counter()
            section = slice(start, start + block_pixels)
            block = np.ascontiguousarray(flat[:, section].T, dtype=np.float64)
            valid = np.isfinite(block).all(axis=1)
            validity[section] = valid
            median[section] = np.median(block, axis=1)
            if tile_width is None:
                rms[section] = block.std(axis=1, ddof=1)
                width_adu = CLIP_MULTIPLIER * rms[section, None]
            else:
                width_adu = tile_width
            block -= median[section, None]
            outside = np.abs(block) > width_adu
            clip_count[section] = outside.sum(axis=1)
            block[outside] = 0.0
            stats["centered_rms"][section] = block.std(axis=1)
            stats["centered_median"][section] = np.median(block, axis=1)
            times["clip_center"] = times.get("clip_center", 0.0) + perf_counter() - t

            t = perf_counter()
            stat, critical = screen_traces(block[None], rng=rng, block_pixels=block_pixels)
            ad[section] = np.where(valid, stat[0], np.nan)
            screened = valid & (ad[section] > critical[-1])
            selected = valid if force_all else screened
            ad_mask[section] = screened
            candidate_mask[section] = selected
            times["anderson_darling"] = times.get("anderson_darling", 0.0) + perf_counter() - t

            t = perf_counter()
            for row, finite, candidate in zip(block, valid, selected, strict=True):
                if finite:
                    left, counts, test = make_histogram(row, frame_test if candidate else None)
                else:
                    left, counts, test = np.nan, np.empty(0, dtype=np.uint32), None
                all_left.append(left)
                all_counts.append(counts)
                if candidate:
                    candidate_left.append(left)
                    candidate_counts.append(counts)
                    test_counts.append(test)
            times["histogram"] = times.get("histogram", 0.0) + perf_counter() - t
        usage.mark("screen_and_bin")

        coords = np.argwhere(candidate_mask.reshape(height, width)).astype(np.int32)
        pixel_rng = np.random.Generator(np.random.PCG64(split_seed))
        pixels_heldout = pixel_rng.random((height, width)) < 0.20
        hist = pack_histograms(candidate_left, candidate_counts)
        hist["test_counts"] = np.concatenate(test_counts) if test_counts else np.empty(0, dtype=np.uint32)
        hist["train_counts"] = hist["counts"] - hist["test_counts"]
        save_npz(out / "hist.npz", hist)
        save_npz(out / "all_hist.npz", pack_histograms(all_left, all_counts))
        save_npz(out / "screen.npz", {
            **{name: array.reshape(height, width) for name, array in stats.items()},
            "ad_mask": ad_mask.reshape(height, width),
            "candidate_mask": candidate_mask.reshape(height, width),
            "valid_trace": validity.reshape(height, width),
            "clipped_sample_count": clip_count.reshape(height, width),
            "coords": coords,
            "sensor_coords": coords + origin,
            "split": pixels_heldout[candidate_mask.reshape(height, width)].astype(np.uint8),
            "frame_test_mask": frame_test,
        })
        usage.mark("write_artifacts")

        meta = {
            "schema_version": 1,
            "sensor": sensor,
            "frame_count": n_frames,
            "shape": list(stack.shape),
            "dtype": stack.dtype.str,
            "origin": origin.tolist(),
            "coordinate_order": "zero-based row, column",
            "raw": relative(raw, out),
            "raw_sha256": raw_sha,
            "ordered_frame_manifest": relative(frame_manifest, out),
            "ordered_frame_manifest_sha256": frames_sha,
            "frame_order": input_details.get("order", "raw array axis zero as supplied"),
            "source_metadata": relative(source_metadata, out),
            "source_metadata_sha256": digest(source_metadata) if source_metadata else None,
            "overscan": input_details.get("overscan"),
            "dither_seed": dither_seed,
            "dither_rng": "PCG64, uniform [-0.5, 0.5) in row-column-frame order, screening only",
            "ad_critical": critical.tolist(),
            "ad_threshold": float(critical[-1]),
            "force_all": force_all,
            "candidate_count": len(coords),
            "ad_reject_count": int(ad_mask.sum()),
            "invalid_trace_count": int(np.count_nonzero(~validity)),
            "clip_scale": clip_scale,
            "clip_multiplier": CLIP_MULTIPLIER,
            "clip_rule": "Replace values strictly beyond median ± width with the median, then subtract the median",
            "tile_clip_width_adu": tile_width,
            "bin_width_adu": BIN_WIDTH_ADU,
            "bin_rule": "Minimum-centered one-ADU bins, last edge inclusive, all counts conserved",
            "pixel_split_seed": split_seed,
            "pixel_split_rule": "Independent PCG64 uniform per tile pixel in row-major order, held out when below 0.2",
            "frame_split_rule": "Last fifth of each of up to five contiguous blocks in saved frame order, clipped and binned on the shared full-trace grid",
            "artifact_sha256": {name: digest(out / name) for name in ("screen.npz", "hist.npz", "all_hist.npz")},
            "component_wall_seconds": times,
            "resources": usage.summary(),
        }
        save_json(metadata_path, meta)
    return meta
