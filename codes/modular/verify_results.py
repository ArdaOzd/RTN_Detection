"""Independently verify one RTN comparison dataset and its fit archives."""

import argparse
import base64
import csv
import gzip
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

import numpy as np


PAPER_INPUTS = {"c4": (999, (0, 0)), "c5": (10_000, (256, 256))}
PAPER_ACQUISITIONS = {"c4": "20240328_152543", "c5": "20241223_034059"}
PARAMETER_COUNT = {1: 2, 3: 5, 5: 8}
ROUND_BACKENDS = {"cpu", "gpu_codes", "gpu_codes_w0"}
FIT_COLUMNS = (
    "weighted_sse", "unweighted_sse", "jacobian_rank", "condition_number",
    "status", "converged", "nfev", "start_index", "dof", "reduced_chi2",
    "covariance_valid", "coincident_shifts", "heldout_weighted_sse",
    "heldout_unweighted_sse", "bic", "review_pass",
)


class VerificationError(ValueError):
    """An artifact failed an independent check."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def same(actual, expected, message):
    require(np.array_equal(actual, expected), message)


def close(actual, expected, message, *, rtol=2e-6, atol=1e-9):
    require(np.allclose(actual, expected, rtol=rtol, atol=atol), message)


def read_metadata(directory):
    return json.loads((directory / "metadata.json").read_text())


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def resolve_reference(directory, reference):
    path = Path(reference)
    return path if path.is_absolute() else directory / path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_manifest(directory, metadata, override, paper):
    reference = metadata.get("ordered_frame_manifest")
    digest = metadata.get("ordered_frame_manifest_sha256")
    require(not paper or (reference and digest), "paper data needs an ordered manifest and digest")
    if override is None and not reference:
        return None
    manifest_path = override or resolve_reference(directory, reference)
    require(manifest_path.is_file(), "ordered frame manifest missing")
    content = manifest_path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == digest, "ordered frame manifest SHA-256 mismatch")
    lines = content.decode().splitlines()
    require(len(lines) == metadata["frame_count"], "manifest line count differs from frame count")
    require(len(set(lines)) == len(lines) and all(line.strip() for line in lines),
            "ordered frame manifest has duplicate or blank entries")
    if paper or manifest_path.suffix == ".jsonl":
        records = [json.loads(line) for line in lines]
        names = [entry["name"] for entry in records]
        require(len(set(names)) == len(names), "FITS manifest lists some frames more than once")
        for index, entry in enumerate(records):
            name = names[index]
            require(entry["index"] == index and type(entry["bytes"]) is int and entry["bytes"] > 0,
                    "FITS manifest index or file size is invalid")
            require(Path(name).name == name and name.endswith(".fits"), "invalid FITS manifest entry")
        return records
    return lines


def verify_ingest(directory, metadata, tile_override, paper):
    reference = metadata.get("source_metadata")
    if tile_override is None and not reference:
        require(not paper, "paper data needs original FITS tile metadata")
        return None
    path = tile_override or resolve_reference(directory, reference)
    require(sha256(path) == metadata["source_metadata_sha256"], "original FITS tile metadata digest mismatch")
    tile = json.loads(path.read_text())
    for key, ingest_key in (("sensor", "sensor"), ("shape", "shape_fyx"), ("origin", "active_origin_yx"),
                            ("dtype", "dtype"), ("raw_sha256", "raw_npy_sha256"),
                            ("ordered_frame_manifest_sha256", "frames_sha256")):
        require(metadata[key] == tile[ingest_key], f"original FITS and prepared {key} disagree")
    if paper:
        require(tile["source_acquisition"] == PAPER_ACQUISITIONS[metadata["sensor"]], "wrong paper acquisition")
        require(tile["source_hdu"] == 1, "wrong source FITS HDU")
        row, col = metadata["origin"]
        require(tile["source_rows_stop_exclusive"] == [row, row + 256]
                and tile["source_columns_stop_exclusive"] == [col, col + 256], "wrong source FITS bounds")
    return tile


def verify_fits_frames(source, manifest, ingest, raw):
    from astropy.io import fits

    require(ingest is not None and manifest is not None, "FITS readback requires an ingest record and manifest")
    require(source.name == ingest["source_acquisition"], "FITS source differs from the ingested acquisition")
    y0, y1 = ingest["source_rows_stop_exclusive"]
    x0, x1 = ingest["source_columns_stop_exclusive"]
    indexes = np.unique(np.linspace(0, len(manifest) - 1, min(5, len(manifest)), dtype=int))
    for index in indexes:
        entry = manifest[index]
        path = source / entry["name"]
        require(path.stat().st_size == entry["bytes"], f"FITS frame size differs at ordered index {index}")
        with fits.open(path, memmap=True) as hdus:
            image = hdus[ingest["source_hdu"]].section[y0:y1, x0:x1]
            same(raw[index], image, f"raw tile differs from original FITS at ordered index {index}")
    return len(indexes)


def verify_raw(raw_path, metadata, screen, hist, all_hist, manifest, ingest, fits_source):
    from scipy.stats import anderson

    require(sha256(raw_path) == metadata["raw_sha256"], "raw FITS stack SHA-256 mismatch")
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    layout = metadata.get("raw_layout", "frames-first")
    require(layout in ("frames-first", "frames-last"), "unknown NPY storage layout")
    if layout == "frames-last":
        raw = raw.transpose(2, 0, 1)
    require(raw.shape == tuple(metadata["shape"]), "raw FITS stack dimensions differ from metadata")
    require(raw.dtype.str == metadata["dtype"], "raw FITS stack dtype differs from metadata")
    coordinate_grid = np.argwhere(screen["valid_trace"])
    candidates = screen["coords"]
    grid_sample = np.linspace(0, len(coordinate_grid) - 1, min(24, len(coordinate_grid)), dtype=int)
    candidate_sample = np.linspace(0, len(candidates) - 1, min(12, len(candidates)), dtype=int)
    pixels = np.unique(np.concatenate((coordinate_grid[grid_sample], candidates[candidate_sample])), axis=0)
    samples = raw[:, pixels[:, 0], pixels[:, 1]].astype(np.float64)
    medians = np.median(samples, axis=0)
    rms = samples.std(axis=0, ddof=1)
    actual_medians = screen["median"][tuple(pixels.T)]
    close(actual_medians, medians, "saved median differs from raw FITS stack")
    close(screen["rms"][tuple(pixels.T)], rms, "saved sample SD differs from raw FITS stack")
    if metadata["clip_scale"] == "pixel":
        scales = rms
    else:
        require(metadata["clip_scale"] == "tile", "unrecognized clipping scale")
        scales = np.median(screen["rms"][np.isfinite(screen["rms"])])
        close(metadata["tile_clip_width_adu"], metadata["clip_multiplier"] * scales, "wrong tile-wide clip width")
    centered = samples - medians
    excluded = np.abs(centered) > metadata["clip_multiplier"] * scales
    same(screen["clipped_sample_count"][tuple(pixels.T)], excluded.sum(axis=0),
         "saved clipping counts differ from raw FITS stack")
    centered[excluded] = 0
    test = screen["frame_test_mask"]
    frames, _, columns = raw.shape
    lookup = {tuple(coord): index for index, coord in enumerate(candidates)}
    for column, (row, col) in enumerate(pixels):
        index = row * columns + col
        trace = centered[:, column]
        start, stop = all_hist["offsets"][index : index + 2]
        edges = all_hist["left_center"][index] - 0.5 + np.arange(stop - start + 1)
        same(all_hist["counts"][start:stop], np.histogram(trace, bins=edges)[0],
             f"raw trace histogram differs at tile coordinate ({row}, {col})")
        bit_generator = np.random.PCG64(metadata["dither_seed"])
        bit_generator.advance(int(index * frames))
        jitter = np.random.Generator(bit_generator).random(frames) - 0.5
        direct_ad = anderson(trace + jitter, dist="norm").statistic
        close(screen["ad"][row, col], direct_ad, f"stable AD differs at tile coordinate ({row}, {col})")
        if (row, col) not in lookup:
            continue
        index = lookup[row, col]
        start, stop = hist["offsets"][index : index + 2]
        edges = hist["left_center"][index] - 0.5 + np.arange(stop - start + 1)
        same(hist["test_counts"][start:stop], np.histogram(trace[test], bins=edges)[0],
             f"raw held-out trace histogram differs at candidate index {index}")
    source_samples = verify_fits_frames(fits_source, manifest, ingest, raw) if fits_source is not None else 0
    return len(pixels), source_samples


def verify_all_histograms(all_hist, valid, frames):
    offsets = all_hist["offsets"]
    counts = all_hist["counts"]
    centers = all_hist["left_center"]
    require(offsets.dtype.kind in "iu" and offsets.shape == (valid.size + 1,), "invalid whole-tile histogram offsets")
    require(offsets[0] == 0 and (offsets[1:] >= offsets[:-1]).all(), "whole-tile histogram offsets not monotone")
    require(counts.shape == (offsets[-1],) and counts.dtype.kind in "iu" and (counts >= 0).all(),
            "invalid whole-tile histogram counts")
    require(centers.shape == (valid.size,), "wrong whole-tile bin-center shape")
    valid = valid.ravel()
    same(np.isfinite(centers), valid, "whole-tile bin centers do not match trace validity")
    same(np.diff(offsets) > 0, valid, "whole-tile histogram blocks do not match trace validity")
    if valid.any():
        same(np.add.reduceat(counts, offsets[:-1][valid], dtype=np.int64), np.full(int(valid.sum()), frames),
             "some whole-tile histograms lost or duplicated frames")
    return offsets, counts, centers


def verify_resources(resources, needs_cuda=False):
    require(resources["wall_seconds"] > 0 and resources["cpu_seconds"] >= 0,
            "invalid measured wall or CPU time")
    require(resources["own_high_water_rss_bytes"] > 0 and resources["child_high_water_rss_bytes"] >= 0,
            "invalid process high-water memory")
    require(resources["process_tree_sample_count"] >= 0, "negative process-tree sample count")
    for data in resources["stages"].values():
        require(data["wall_seconds"] >= 0 and data["cpu_seconds"] >= 0, "invalid stage wall or CPU time")
    cuda = resources["cuda_allocator"]
    if needs_cuda:
        require(cuda is not None, "GPU fit has no CUDA allocator measurements")
        require(isinstance(cuda["device"], str) and cuda["device"].strip(), "missing GPU device name")
    if cuda is not None:
        require(0 < cuda["max_allocated_bytes"] <= cuda["max_reserved_bytes"], "invalid CUDA allocator peaks")
    return {"wall_seconds": resources["wall_seconds"], "cpu_seconds": resources["cpu_seconds"],
            "process_tree_samples": resources["process_tree_sample_count"], "cuda_verified": cuda is not None}


def verify_telemetry(directory):
    process_file = directory / "process-time.json"
    if not process_file.is_file():
        process_file = directory / "preparation.time"
    measured = json.loads(process_file.read_text())
    require(measured["exit_code"] == 0 and measured["max_rss_kib"] > 0, "telemetry reports failed or unmeasured process")
    require(all(measured[key] >= 0 for key in ("wall_seconds", "user_seconds", "system_seconds")),
            "telemetry reports negative time")
    result = {key: measured[key] for key in ("wall_seconds", "user_seconds", "system_seconds", "max_rss_kib")}
    gpu_file = directory / "nvidia-smi.csv"
    if not gpu_file.is_file():
        return result
    with gpu_file.open(newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        header = next(reader, [])
        require(len(header) == 8 and header[:3] == ["timestamp", "name", "driver_version"],
                "unrecognized nvidia-smi telemetry header")
        samples = list(reader)
    require(all(len(row) == 8 and row[1].strip() for row in samples), "malformed GPU telemetry")
    require(len({row[1].strip() for row in samples}) == 1, "expected telemetry from a single GPU model")
    for row in samples:
        require(all(0 <= float(value) <= 100 for value in row[3:5]), "GPU utilization is outside 0–100 percent")
        require(0 <= float(row[5]) <= float(row[6]), "GPU reported memory outside capacity")
    result["gpu_samples"] = len(samples)
    if samples:
        result["gpu_peak_measured_mib"] = max(float(row[5]) for row in samples)
    return result


def verify_prepared(directory, sensor, paper, manifest_override, tile_override, raw_override, fits_source):
    metadata = read_metadata(directory)
    screen = read_arrays(directory / "screen.npz")
    hist = read_arrays(directory / "hist.npz")
    all_hist = read_arrays(directory / "all_hist.npz")
    require(metadata["sensor"] == sensor, "prepared sensor differs from requested sensor")
    frames, rows, columns = metadata["shape"]
    require(metadata["frame_count"] == frames and frames >= 2 and rows > 0 and columns > 0,
            "invalid frame count or tile dimensions")
    require(metadata["bin_width_adu"] == 1, "unexpected histogram bin width")
    if paper:
        expected_frames, origin = PAPER_INPUTS[sensor]
        require((frames, rows, columns) == (expected_frames, 256, 256),
                "paper tile dimensions or frame count mismatch")
        same(metadata["origin"], origin, "wrong paper tile origin")
    manifest = verify_manifest(directory, metadata, manifest_override, paper)
    ingest = verify_ingest(directory, metadata, tile_override, paper)
    for name in ("screen.npz", "hist.npz", "all_hist.npz"):
        require(sha256(directory / name) == metadata["artifact_sha256"][name], f"prepared {name} digest mismatch")

    for key in ("ad", "median", "rms", "clipped_sample_count", "ad_mask", "candidate_mask", "valid_trace"):
        require(screen[key].shape == (rows, columns), f"invalid screen map shape for {key}")
    for key in ("ad_mask", "candidate_mask", "valid_trace"):
        require(screen[key].dtype.kind == "b", f"{key} must store a Boolean mask")
    valid = screen["valid_trace"]
    require(not paper or valid.all(), "paper tile contains invalid traces")
    require(np.isfinite(screen["median"][valid]).all(), "nonfinite preprocessed median")
    require((np.isfinite(screen["rms"][valid]) & (screen["rms"][valid] >= 0)).all(), "invalid sample SD")
    clipped = screen["clipped_sample_count"]
    require(clipped.dtype.kind in "iu" and ((clipped >= 0) & (clipped <= frames)).all(),
            "invalid clipped-sample counts")
    require(np.isfinite(screen["ad"][valid]).all(), "nonfinite AD on valid trace")
    same(screen["ad_mask"], screen["ad"] > metadata["ad_threshold"], "AD mask and threshold disagree")
    if paper:
        same(screen["candidate_mask"], screen["ad_mask"], "paper candidate mask differs from AD mask")
    coords = np.argwhere(screen["candidate_mask"])
    same(screen["coords"], coords, "candidate coordinate order or membership mismatch")
    same(screen["sensor_coords"], coords + metadata["origin"], "incorrect camera-native coordinates")
    split = screen["split"]
    require(split.shape == (len(coords),) and np.isin(split, [0, 1]).all(), "invalid pixel split")
    test_mask = screen["frame_test_mask"]
    require(test_mask.shape == (frames,) and test_mask.dtype.kind == "b" and 0 < test_mask.sum() < frames,
            "invalid frame holdout membership")
    expected_pixels = np.random.default_rng(metadata["pixel_split_seed"]).random((rows, columns)) < 0.2
    same(split, expected_pixels[tuple(coords.T)].astype(int), "pixel split disagrees with its seed")

    offsets = hist["offsets"]
    require(offsets.dtype.kind in "iu" and offsets.shape == (len(coords) + 1,),
            "invalid histogram offsets")
    require(offsets[0] == 0 and (offsets[1:] > offsets[:-1]).all(),
            "histogram offsets do not partition positive-length blocks")
    left_center = hist["left_center"]
    require(left_center.shape == (len(coords),) and np.isfinite(left_center).all(),
            "invalid histogram bin centers")
    for key in ("counts", "train_counts", "test_counts"):
        count = hist[key]
        require(count.shape == (offsets[-1],) and count.dtype.kind in "iu" and (count >= 0).all(),
                f"invalid integer bin counts in {key}")
    same(hist["counts"], hist["train_counts"] + hist["test_counts"],
         "train and test histograms do not sum to the full histograms")
    if len(coords):
        same(np.add.reduceat(hist["counts"], offsets[:-1], dtype=np.int64), np.full(len(coords), frames),
             "some histograms lost or duplicated frames")
        same(np.add.reduceat(hist["test_counts"], offsets[:-1], dtype=np.int64), np.full(len(coords), test_mask.sum()),
             "some test histograms lost or duplicated held-out frames")
    all_offsets, all_counts, all_centers = verify_all_histograms(all_hist, valid, frames)
    flattened = coords[:, 0] * columns + coords[:, 1]
    same(all_centers[flattened], left_center, "candidate and whole-tile bin centers differ")
    same(np.diff(all_offsets)[flattened], np.diff(offsets), "candidate and whole-tile row lengths differ")
    for index, tile_index in enumerate(flattened):
        top, bottom = all_offsets[tile_index : tile_index + 2]
        start, stop = offsets[index : index + 2]
        same(all_counts[top:bottom], hist["counts"][start:stop], "candidate and whole-tile counts disagree")
    require(metadata["candidate_count"] == len(coords) and metadata["ad_reject_count"] == int(screen["ad_mask"].sum()),
            "metadata screening counts differ from the actual masks")
    raw_path = raw_override
    if raw_path is None and metadata.get("raw"):
        candidate = resolve_reference(directory, metadata["raw"])
        if candidate.is_file():
            raw_path = candidate
    require(fits_source is None or raw_path is not None, "original FITS verification needs retained raw tile")
    checked_raw, checked_fits = (0, 0)
    if raw_path is not None:
        checked_raw, checked_fits = verify_raw(raw_path, metadata, screen, hist, all_hist, manifest, ingest, fits_source)
    summary = {
        "sensor": sensor,
        "shape": metadata["shape"],
        "ad_candidates": int(screen["ad_mask"].sum()),
        "fitted_candidates": len(coords),
        "manifest_verified": manifest is not None,
        "original_fits_frames_verified": checked_fits,
        "raw_histograms_verified": checked_raw,
        "resources": verify_resources(metadata["resources"]),
    }
    return metadata, screen, hist, summary


def mixture_density(components, params, x, *, check_bounds=True):
    if components == 1:
        center, width = params.T
        weights = np.ones((len(params), 1))
        means = center[:, None]
    else:
        sides = params[:, : components - 1]
        center = params[:, components - 1]
        width = params[:, -1]
        shifted = params[:, components:-1]
        weights = np.column_stack((1 - sides.sum(axis=1), sides))
        shifts = np.column_stack((np.zeros(len(params)), np.repeat(shifted, 2, axis=1)))
        signs = np.array([0] + [-1, 1] * (components // 2))
        means = center[:, None] + shifts * signs
    if check_bounds:
        require((width > 0).all() and (weights >= -1e-8).all(), "invalid Gaussian width or component area")
    z = (x[:, None] - means) / width[:, None]
    return (weights * np.exp(-0.5 * z**2)).sum(axis=1) / (np.sqrt(2 * np.pi) * width)


def reconstruct_scores(components, params, hist, candidate_index, key):
    hist_offsets = hist["offsets"]
    weighted, unweighted = [], []
    for start in range(0, len(params), 128):
        index = candidate_index[start : start + 128]
        local_param = params[start : start + 128]
        lengths = hist_offsets[index + 1] - hist_offsets[index]
        repeated_start = np.repeat(hist_offsets[index], lengths)
        row_offsets = np.r_[0, lengths.cumsum()[:-1]]
        bins = np.arange(len(repeated_start)) - np.repeat(row_offsets, lengths)
        repeated_center = np.repeat(hist["left_center"][index], lengths)
        density = mixture_density(components, np.repeat(local_param, lengths, axis=0), bins + repeated_center)
        counts = hist[key][repeated_start + bins]
        frame_counts = np.add.reduceat(counts, row_offsets, dtype=np.int64)
        require((frame_counts > 0).all(), "saved fit uses an empty histogram")
        residual = density - counts / np.repeat(frame_counts, lengths)
        sigma = np.sqrt(counts + 1) / np.repeat(frame_counts, lengths)
        weighted.extend(np.add.reduceat((residual / sigma)**2, row_offsets))
        unweighted.extend(np.add.reduceat(residual**2, row_offsets))
    return np.asarray(weighted), np.asarray(unweighted)


def verify_covariance_samples(fields, components, hist, index, counts_key):
    eligible = np.flatnonzero(fields["covariance_valid"] & (fields["condition_number"] < 300))
    if not len(eligible):
        return 0
    rows = eligible[np.linspace(0, len(eligible) - 1, min(5, len(eligible)), dtype=int)]
    for row in rows:
        candidate = index[row]
        start, stop = hist["offsets"][candidate : candidate + 2]
        center = hist["left_center"][candidate] + np.arange(stop - start)
        counts = hist[counts_key][start:stop]
        target_scale = counts.sum() / np.sqrt(counts + 1)
        params = fields["params"][row]
        step_sizes = 1e-5 * np.maximum(1, np.abs(params))
        jacobian = []
        for column, step in enumerate(step_sizes):
            delta = np.zeros(len(params))
            delta[column] = step
            upper = np.repeat((params + delta)[None, :], len(center), axis=0)
            lower = np.repeat((params - delta)[None, :], len(center), axis=0)
            # A finite difference around a zero weight may extend outside its physical bound.
            upper_density = mixture_density(components, upper, center, check_bounds=False)
            lower_density = mixture_density(components, lower, center, check_bounds=False)
            jacobian.append((upper_density - lower_density) * target_scale / (2 * step))
        numerical_jacobian = np.column_stack(jacobian)
        normal = numerical_jacobian.T @ numerical_jacobian
        close(normal @ fields["covariance"][row], np.eye(len(params)),
              f"{components}G covariance differs from the independently differentiated weighted fit", atol=5e-5)
    return len(rows)


def verify_family(fits, components, fit_split, hist, index):
    prefix = f"g{components}_"
    fields = {key[len(prefix):]: value for key, value in fits.items() if key.startswith(prefix)}
    n = len(index)
    k = PARAMETER_COUNT[components]
    for key, shape in (("params", (n, k)), ("errors", (n, k)), ("covariance", (n, k, k)),
                       ("active_bounds", (n, k)), *((name, (n,)) for name in FIT_COLUMNS)):
        require(fields[key].shape == shape, f"wrong {components}G {key} shape")
    params = fields["params"]
    finite_params = np.isfinite(params).all(axis=1)
    weighted = fields["weighted_sse"]
    unweighted = fields["unweighted_sse"]
    same(np.isfinite(weighted), finite_params, f"{components}G weighted scores and fitted rows disagree")
    same(np.isfinite(unweighted), finite_params, f"{components}G unweighted scores and fitted rows disagree")
    rank = fields["jacobian_rank"]
    require((rank[finite_params] <= k).all() and (rank[finite_params] >= 0).all(),
            f"impossible {components}G Jacobian rank")
    require((~fields["converged"].astype(bool) | finite_params).all(),
            f"{components}G marks missing parameters converged")
    require((fields["nfev"] >= 0).all(), f"negative {components}G optimizer evaluation count")
    covariance_valid = fields["covariance_valid"].astype(bool)
    require((~covariance_valid | (finite_params & (rank == k))).all(),
            f"{components}G marks unavailable or rank-deficient covariance valid")
    covariance = fields["covariance"][covariance_valid]
    errors = fields["errors"][covariance_valid]
    expected_diagonal = np.diagonal(covariance, axis1=1, axis2=2)
    require(np.isfinite(covariance).all() and np.isfinite(errors).all(), f"nonfinite valid {components}G covariance")
    require((errors >= 0).all(), f"negative {components}G standard error")
    close(covariance, covariance.swapaxes(1, 2), f"asymmetric valid {components}G covariance")
    close(errors**2, expected_diagonal, f"{components}G covariance diagonal and squared errors differ")
    if len(covariance):
        tolerance = np.maximum(1, np.max(np.abs(covariance), axis=(1, 2))) * 1e-9
        require((np.linalg.eigvalsh(covariance)[:, 0] >= -tolerance).all(),
                f"valid {components}G covariance is not positive semidefinite")
    if components == 5:
        shifts = params[finite_params, -3:-1]
        require((shifts[:, 0] <= shifts[:, 1]).all(), "5G inner and outer shifts are reversed")

    train_key = "train_counts" if fit_split == "train" else "counts"
    covariance_checked = verify_covariance_samples(fields, components, hist, index, train_key)
    expected_weighted, expected_unweighted = reconstruct_scores(
        components, params[finite_params], hist, index[finite_params], train_key,
    )
    close(weighted[finite_params], expected_weighted, f"{components}G weighted SSE cannot be reconstructed")
    close(unweighted[finite_params], expected_unweighted, f"{components}G plain SSE cannot be reconstructed")
    lengths = np.diff(hist["offsets"])[index[finite_params]]
    same(fields["dof"][finite_params], np.maximum(lengths - k, 0), f"incorrect {components}G degrees of freedom")
    close(fields["reduced_chi2"][finite_params], expected_weighted / (lengths - k),
          f"{components}G reduced chi-squared cannot be reconstructed")
    close(fields["bic"][finite_params], expected_weighted + k * np.log(lengths),
          f"{components}G BIC does not match stored score and parameter count")
    if fit_split == "train":
        expected_weighted, expected_unweighted = reconstruct_scores(
            components, params[finite_params], hist, index[finite_params], "test_counts",
        )
        close(fields["heldout_weighted_sse"][finite_params], expected_weighted,
              f"{components}G held-out weighted SSE cannot be reconstructed")
        close(fields["heldout_unweighted_sse"][finite_params], expected_unweighted,
              f"{components}G held-out plain SSE cannot be reconstructed")
    else:
        require(np.isnan(fields["heldout_weighted_sse"]).all() and np.isnan(fields["heldout_unweighted_sse"]).all(),
                "full-frame fit supplied held-out scores")
    return {
        "available": int(finite_params.sum()),
        "converged": int(fields["converged"].sum()),
        "covariance_valid": int(covariance_valid.sum()),
        "covariance_numerical_check": covariance_checked,
        "rank_deficient": int((finite_params & (rank < k)).sum()),
        "unavailable": int((~finite_params).sum()),
    }


def counts_by_class(labels):
    values, counts = np.unique(labels, return_counts=True)
    return {str(value): int(count) for value, count in zip(values, counts)}


def improvement_mask(proposed, incumbent, config):
    threshold = np.maximum(config["absolute_tolerance"], config["relative_tolerance"] * incumbent)
    return np.isfinite(proposed) & (~np.isfinite(incumbent) | (proposed < incumbent - threshold))


def verify_refinement_scan(kind, family, fields, allowed_rows, original, fits, hist, policy):
    if not len(allowed_rows):
        require(not len(fields["rows"]), "refinement attempted a trial outside an empty scope")
        return
    rows = fields["scan_rows"]
    seed_scores = fields["scan_seed_weighted_sse"]
    flags = fields["scan_trigger_flags"]
    same(rows, allowed_rows, "refinement scan did not cover the designated scope exactly")
    require(seed_scores.shape == (len(rows), 2) and flags.shape == (len(rows),), "invalid refinement scan shape")
    prior = original[f"g{family}_weighted_sse"][rows]
    bins = np.diff(hist["offsets"])[original["candidate_index"][rows]]
    minimum = np.min(seed_scores, axis=1)
    eligible = (bins > PARAMETER_COUNT[family]) & np.isfinite(minimum)
    if kind == "residual":
        anchors = np.zeros(len(rows), dtype=np.uint8) if family == 3 else fits["r2_g3_objective_kind"][rows]
        same(fields["scan_anchor_kind"], anchors, "residual scan used a different lower-family anchor")
        if policy is True:
            expected = eligible.astype(np.uint8)
        else:
            recovery = eligible & ~np.isfinite(prior)
            gain = eligible & np.isfinite(prior) & (minimum < (1 - policy["projection_margin"]) * prior)
            expected = gain.astype(np.uint8) + 2 * recovery.astype(np.uint8)
    else:
        expected = np.zeros(len(rows), dtype=np.uint8)
        if "projection_margin" in policy:
            expected += eligible & (minimum < (1 - policy["projection_margin"]) * prior)
        if "unexplained_fraction" in policy:
            one = original["g1_weighted_sse"][rows]
            five = original["g5_weighted_sse"][rows]
            total_gain = one - five
            gain = (total_gain >= 3 * np.log(bins)) & (prior - five >= policy["unexplained_fraction"] * total_gain)
            expected += 2 * (eligible & gain).astype(np.uint8)
    same(flags, expected, "refinement scan flags disagree with the frozen weighted-score trigger")
    triggered = flags != 0
    same(fields["rows"], rows[triggered], "refinement attempted rows differ from its frozen gate")
    if triggered.any():
        same(fields["trigger_flags"], flags[triggered], "refinement trial trigger flags differ from its scan")
        same(fields["seed_weighted_sse"], seed_scores[triggered], "refinement trial seeds differ from their scan")


def verify_refinement_trials(family, original, fits, trials, metadata, allowed_rows, hist):
    prefix = f"g{family}_"
    score = prefix + "weighted_sse"
    previous = original[score]
    raw_score = previous.copy()
    review_score = previous.copy()
    review_class = original[prefix + "review_pass"].copy()
    raw_kind = np.zeros(len(previous), dtype=np.uint8)
    installed = raw_kind.copy()
    triggered = np.zeros(len(previous), dtype=bool)
    config = metadata["refinement_config"]
    family_policy = config["policy"]["families"].get(str(family), {})
    checked = 0
    for kind, code in (("residual", 1), ("nested", 2)):
        marker = prefix + kind + "_"
        if not family_policy.get(kind):
            require(not any(key.startswith(marker) for key in trials), "trial archive includes a disabled strategy")
            continue
        fields = {key.removeprefix(marker): value for key, value in trials.items() if key.startswith(marker)}
        rows = fields["rows"]
        require(rows.ndim == 1 and rows.dtype.kind in "iu" and (rows[1:] > rows[:-1]).all()
                and np.isin(rows, allowed_rows).all(), "trial contains duplicate, unordered or out-of-scope fit rows")
        verify_refinement_scan(kind, family, fields, allowed_rows, original, fits, hist, family_policy[kind])
        triggered[rows] = True
        if not len(rows):
            continue
        starts = fields["starts"]
        require(starts.shape == (len(rows), 2, PARAMETER_COUNT[family]), "invalid trial start parameter shape")
        require(fields["seed_weighted_sse"].shape == starts.shape[:2], "invalid trial starting objective shape")
        candidate_indices = original["candidate_index"][rows]
        count_key = "train_counts" if metadata["fit_split"] == "train" else "counts"
        for start in range(starts.shape[1]):
            weighted, _ = reconstruct_scores(family, starts[:, start], hist, candidate_indices, count_key)
            close(fields["seed_weighted_sse"][:, start], weighted, "refinement start score cannot be reconstructed")
        trial_fits = {prefix + key: value for key, value in fields.items()}
        verify_family(trial_fits, family, metadata["fit_split"], hist, candidate_indices)
        checked += len(rows)

        proposal = fields["weighted_sse"]
        better_raw = improvement_mask(proposal, raw_score[rows], config)
        raw_score[rows[better_raw]] = proposal[better_raw]
        raw_kind[rows[better_raw]] = code
        proposed_review = fields["review_pass"].astype(int)
        current_review = review_class[rows].astype(int)
        strong_enough = improvement_mask(proposal, previous[rows], config)
        better_primary = improvement_mask(proposal, review_score[rows], config)
        takes_priority = (proposed_review > current_review) | ((proposed_review == current_review) & better_primary)
        replacement = strong_enough & takes_priority
        installed[rows[replacement]] = code
        review_score[rows[replacement]] = proposal[replacement]
        review_class[rows[replacement]] = fields["review_pass"][replacement]
        recorded = fits[f"r2_g{family}_trial_kind"][rows] == code
        for key in original:
            if key.startswith(prefix):
                require(np.array_equal(fits[key][rows[recorded]], fields[key.removeprefix(prefix)][recorded],
                                       equal_nan=True), f"installed refinement {key} differs from its trial")
    stem = f"r2_g{family}_"
    same(fits[stem + "triggered"], triggered, "refinement trigger mask differs from archived attempts")
    same(fits[stem + "trial_kind"], installed, "refinement installed a different review-priority trial")
    same(fits[stem + "accepted"], installed != 0, "refinement acceptance mask differs from installed trials")
    same(fits[stem + "objective_kind"], raw_kind, "refinement selected a different best raw trial")
    same(fits[stem + "objective_improved"], raw_kind != 0, "raw objective improvement mask differs from the trials")
    require(np.array_equal(fits[stem + "best_weighted_sse"], raw_score, equal_nan=True),
            "archive best raw objective differs from the trials")
    require(np.array_equal(fits[score], review_score, equal_nan=True), "archive review objective differs from the trials")
    return checked


def verify_refinement(directory, metadata, fits, model_counts, hist):
    baseline_dir = resolve_reference(directory, metadata["baseline"])
    require(sha256(baseline_dir / "metadata.json") == metadata["baseline_metadata_sha256"],
            "refinement baseline metadata digest mismatch")
    require(sha256(baseline_dir / "fits.npz") == metadata["baseline_fits_sha256"],
            "refinement baseline fit digest mismatch")
    require(sha256(directory / "trials.npz") == metadata["trials_sha256"], "refinement trials digest mismatch")
    trials = read_arrays(directory / "trials.npz")
    original = read_arrays(baseline_dir / "fits.npz")
    for key in ("candidate_index", "coords", "sensor_coords", "split"):
        same(fits[key], original[key], f"refinement changed baseline {key}")
    all_triggered = np.zeros(len(fits["candidate_index"]), dtype=bool)
    config = metadata["refinement_config"]
    body = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(body).hexdigest() == metadata["refinement_fingerprint"],
            "refinement configuration fingerprint mismatch")
    for digest_field in ("prepared_metadata_sha256", "baseline_metadata_sha256", "baseline_fits_sha256"):
        require(config[digest_field] == metadata[digest_field], "refinement configuration source digest mismatch")
    scope = metadata["refinement_scope"]
    require(scope == config["scope"] and scope in {"all", "development", "heldout"}, "invalid refinement scope")
    allowed_rows = np.arange(len(all_triggered)) if scope == "all" else np.flatnonzero(fits["split"] == (scope == "heldout"))
    limit = config["max_rows"]
    if limit is not None and len(allowed_rows) > limit:
        allowed_rows = np.sort(np.random.default_rng(config["policy"]["seed"]).choice(allowed_rows, limit, replace=False))
    require(len(allowed_rows) == metadata["refinement_candidate_count"], "refinement candidate scope size mismatch")
    summary = {}
    for family in model_counts:
        prefix = f"g{family}_"
        if family == 1:
            accepted = np.zeros_like(all_triggered)
        else:
            fields = f"r2_g{family}_"
            triggered = fits[fields + "triggered"]
            accepted = fits[fields + "accepted"]
            improved = fits[fields + "objective_improved"]
            strategy = fits[fields + "trial_kind"]
            for mask in (triggered, accepted, improved):
                require(mask.dtype.kind == "b" and mask.shape == all_triggered.shape,
                        "invalid refinement decision mask")
            require((~accepted | improved).all() and (~improved | triggered).all(),
                    "refinement accepted a candidate before a measured improvement")
            require(strategy.shape == triggered.shape and np.isin(strategy, [0, 1, 2]).all(),
                    "refinement refers to an invalid trial strategy")
            old_score, new_score = original[prefix + "weighted_sse"], fits[prefix + "weighted_sse"]
            best_score = fits[fields + "best_weighted_sse"]
            require(best_score.shape == triggered.shape, "bad refinement best-score shape")
            require((np.isfinite(new_score[accepted])
                     & (~np.isfinite(old_score[accepted]) | (new_score[accepted] < old_score[accepted]))).all(),
                    "refinement replaced an incumbent without improving its weighted objective")
            require((np.isfinite(best_score[improved])
                     & (~np.isfinite(old_score[improved]) | (best_score[improved] < old_score[improved]))).all(),
                    "a refinement marked an improved trial without a lower archived objective")
            require((~original[prefix + "review_pass"][accepted] | fits[prefix + "review_pass"][accepted]).all(),
                    "a refinement replaced a review-admissible incumbent with an inadmissible attempt")
            all_triggered |= triggered
            checked = verify_refinement_trials(family, original, fits, trials, metadata, allowed_rows, hist)
            summary[str(family)] = {"triggered": int(triggered.sum()), "objective_improved": int(improved.sum()),
                                    "accepted": int(accepted.sum()), "attempts_verified": checked}
        for key in original:
            if key.startswith(prefix):
                require(np.array_equal(original[key][~accepted], fits[key][~accepted], equal_nan=True),
                        f"refinement changed unaccepted baseline {key}")
    same(fits["r2_triggered"], all_triggered, "combined refinement trigger differs from its family masks")
    return summary


def verify_fit(directory, prepared, sensor, screen, hist, paper):
    metadata = read_metadata(directory)
    require(metadata["sensor"] == sensor, "fit metadata changed sensor")
    require(sha256(prepared / "metadata.json") == metadata["prepared_metadata_sha256"],
            "fit references a different prepared dataset")
    require(sha256(directory / "fits.npz") == metadata["fits_sha256"], "fit archive digest mismatch")
    fits = read_arrays(directory / "fits.npz")
    fit_split = metadata["fit_split"]
    require(fit_split in {"all", "train"}, "unsupported frame split")
    index = fits["candidate_index"]
    n = len(screen["coords"])
    require(index.ndim == 1 and index.dtype.kind in "iu", "candidate identity is not a one-dimensional index")
    require(((0 <= index) & (index < n)).all() and (index[1:] > index[:-1]).all(),
            "fit contains duplicate, unordered or out-of-range candidates")
    pixel_split = metadata["pixel_split"]
    if pixel_split == "all":
        expected = np.arange(n)
    elif pixel_split in {"development", "heldout"}:
        expected = np.flatnonzero(screen["split"] == (pixel_split == "heldout"))
    else:
        require(False, "unsupported pixel split")
    limit = metadata.get("candidate_limit")
    require(not paper or limit is None, "full paper run used a candidate limit")
    if limit is not None and len(expected) > limit:
        expected = np.sort(np.random.default_rng(314159).choice(expected, size=limit, replace=False))
    same(index, expected, "fit candidate coverage differs from the declared tile or split")
    require(len(index) == metadata["candidate_count"], "fit candidate metadata count differs from the archive")
    for key in ("coords", "sensor_coords", "split"):
        same(fits[key], screen[key][index], f"fit archive changed canonical {key}")

    model_counts = tuple(k for k in sorted(PARAMETER_COUNT) if f"g{k}_params" in fits)
    require(bool(model_counts) and model_counts[0] == 1, "run has no 1G model")
    same(metadata["fit_families"], model_counts, "run metadata and model arrays disagree")
    if paper:
        require(model_counts == tuple(PARAMETER_COUNT), "paper comparison must include 1G, 3G and 5G")
    families = {k: verify_family(fits, k, fit_split, hist, index) for k in model_counts}

    for key in ("initial_class", "bic_class", "final_class"):
        labels = fits[key]
        require(labels.shape == index.shape and np.isin(labels, (0, *model_counts)).all(),
                f"invalid {key} model labels")
        for k in model_counts:
            require(np.isfinite(fits[f"g{k}_weighted_sse"][labels == k]).all(),
                    f"{key} references missing {k}G parameters")
    for label, score in (("initial_class", "unweighted_sse"), ("bic_class", "bic"), ("final_class", "bic")):
        values = np.column_stack([fits[f"g{k}_{score}"] for k in model_counts])
        available = np.isfinite(values)
        if label == "final_class":
            available &= np.column_stack([fits[f"g{k}_review_pass"] for k in model_counts]).astype(bool)
        ordinary = np.where(available, values, np.inf)
        winner = np.asarray(model_counts)[ordinary.argmin(axis=1)]
        winner[~available.any(axis=1)] = 0
        same(fits[label], winner, f"{label} does not match archived {score} scores")
        recorded = metadata["class_counts"][label.removesuffix("_class")]
        require(recorded == {str(value): int(np.count_nonzero(winner == value)) for value in (0, *model_counts)},
                f"metadata {label} totals differ from the actual labels")
    backend = metadata["backend"]
    require(backend in ROUND_BACKENDS, "unrecognized comparison fitter backend")
    result = {
        "backend": backend,
        "candidate_count": len(index),
        "fit_split": fit_split,
        "pixel_split": pixel_split,
        "resources": verify_resources(metadata["resources"], paper and backend != "cpu"),
        "models": families,
        "initial_classes": counts_by_class(fits["initial_class"]),
        "final_classes": counts_by_class(fits["final_class"]),
    }
    if "baseline_fits_sha256" in metadata:
        result["refinement"] = verify_refinement(directory, metadata, fits, model_counts, hist)
        result["refinement_scope"] = metadata["refinement_scope"]
        result["policy_sha256"] = metadata["refinement_config"]["policy_sha256"]
    return result


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.payloads = {}
        self.script = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        key = attrs.get("id")
        if key:
            require(key not in self.ids, "report contains duplicate HTML ids")
            self.ids.add(key)
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])
        if tag == "script" and key in {"data-c4", "data-c5"}:
            self.script = key
            self.payloads[key] = ""

    def handle_data(self, data):
        if self.script:
            self.payloads[self.script] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.script = None


def decode_column(field):
    types = {"f8": "<f8", "i4": "<i4", "u1": "u1", "b1": "u1"}
    dtype = types[field["dtype"]]
    values = np.frombuffer(base64.b64decode(field["bytes"], validate=True), dtype=dtype).reshape(field["shape"])
    if field["dtype"] == "b1":
        require(np.isin(values, [0, 1]).all(), "report has non-Boolean values in a Boolean column")
        values = values.astype(bool)
    return values


def report_family_column(method, family, key, methods_by_id, row_index):
    column = method["families"][family][key]
    encoding = column.get("kind")
    if encoding is None:
        return decode_column(column)
    require(encoding in {"base", "patch"}, "unsupported embedded report column encoding")
    base = methods_by_id.get(method.get("baseline"))
    require(base is not None, "embedded report column has no earlier baseline method")
    same(row_index[method["id"]], row_index[base["id"]], "embedded report delta has different candidate order")
    base_values = report_family_column(base, family, key, methods_by_id, row_index)
    if encoding == "base":
        return base_values
    rows = decode_column(column["indices"])
    changes = decode_column(column["data"])
    require(rows.ndim == 1 and rows.dtype.kind in "iu" and (rows[1:] > rows[:-1]).all()
            and ((rows >= 0) & (rows < len(base_values))).all(), "invalid embedded report patch rows")
    require(changes.shape == (len(rows), *base_values.shape[1:]) and changes.dtype == base_values.dtype,
            "embedded report patch does not match its baseline shape or dtype")
    values = base_values.copy()
    values[rows] = changes
    return values


def verify_report_pilots(pilots, coords, development_split, hist, references):
    label_fields = {
        "final": "new_final", "prior": "old_final", "priorSse": "old_weighted_sse",
        "projectedSse": "projected_sse", "trigger": "trigger", "accepted": "accepted_weighted_improvement",
        "eligible": "eligible_for_reviewed_choice",
    }
    decision_fields = {"old_weighted_sse", "seed_weighted_sse", "accepted", "admissible"}
    seen = set()
    examples = []
    for pilot in pilots:
        name = pilot["id"]
        require(name not in seen, "report has duplicate development trial IDs")
        seen.add(name)
        indices = decode_column(pilot["indices"])
        require(indices.ndim == 1 and len(np.unique(indices)) == len(indices)
                and ((indices >= 0) & (indices < len(coords))).all(), "report trial has invalid candidate indices")
        require((development_split[indices] == 0).all(), "report trial includes held-out coordinates")
        reference = references.get(name) if references else None
        if reference is not None:
            archived, metadata = reference
            same(indices, archived["candidate_index"], "report trial candidate indices differ from archive")
            same(coords[indices], archived["coords"], "report trial coordinates differ from archive")
            require(len(indices) == metadata["tested_rows"], "report trial row count differs from metadata")
        for key, field in pilot["labels"].items():
            values = decode_column(field)
            expected_shape = (len(indices), 2) if key == "projectedSse" else indices.shape
            require(values.shape == expected_shape, "invalid report trial label or projection shape")
            if reference is not None:
                require(np.array_equal(values, archived[label_fields[key]], equal_nan=True),
                        f"report trial {key} differs from archive")
        for family, fields in pilot["families"].items():
            family = int(family)
            columns = {}
            for key, field in fields.items():
                values = decode_column(field)
                require(values.shape and values.shape[0] == len(indices), "short report trial fit field")
                if reference is not None:
                    key_prefix = "" if key in decision_fields else "trial_"
                    require(np.array_equal(values, archived[f"{key_prefix}g{family}_{key}"], equal_nan=True),
                            f"report trial {family}G {key} differs from archive")
                if key in {"params", "weighted_sse", "unweighted_sse"}:
                    columns[key] = values
            params = columns["params"]
            require(params.shape == (len(indices), PARAMETER_COUNT[family]), "invalid report trial parameter shape")
            usable = np.flatnonzero(np.isfinite(params).all(axis=1))
            if not len(usable):
                continue
            row = usable[len(usable) // 2]
            candidate = indices[row]
            begin, end = hist["offsets"][candidate : candidate + 2]
            require(end > begin, "report trial fitted example has an empty histogram")
            if reference is not None:
                count_key = "train_counts" if metadata["fit_frame_split"] == "train" else "counts"
                weighted, unweighted = reconstruct_scores(
                    family, params[row : row + 1], hist, np.array([candidate]), count_key,
                )
                close(columns["weighted_sse"][row], weighted[0], "report trial weighted SSE cannot be reconstructed")
                close(columns["unweighted_sse"][row], unweighted[0], "report trial plain SSE cannot be reconstructed")
            else:
                x = hist["left_center"][candidate] + np.arange(end - begin)
                density = mixture_density(family, np.repeat(params[row : row + 1], len(x), axis=0), x)
                require(np.isfinite(density).all() and density.max() > 0, "cannot reconstruct report trial density")
            examples.append({"trial": name, "local_row_column": coords[candidate].tolist(), "model": family})
    require(not references or references.keys() <= seen, "report lacks an expected development trial")
    return examples


def verify_report_payload(data, sensor, expected=None, fit_references=None, pilot_references=None):
    rows, columns = data["shape"]
    coords = np.asarray(data["coords"], dtype=np.int64).reshape(-1, 2)
    indices = coords[:, 0] * columns + coords[:, 1]
    require((indices[1:] > indices[:-1]).all() and (coords >= 0).all()
            and (coords[:, 0] < rows).all() and (coords[:, 1] < columns).all(), "invalid report coordinates")
    same(np.asarray(data["sensorCoords"]).reshape(-1, 2), coords + data["origin"], "invalid report sensor coordinates")
    require(len(data["ad"]) == rows * columns and len(data["rms"]) == rows * columns,
            "report is missing whole-tile maps")
    split = np.asarray(data["split"])
    require(split.shape == (len(coords),) and np.isin(split, [0, 1]).all(), "invalid report pixel split")
    hist = {"left_center" if key == "left" else key: decode_column(field) for key, field in data["hist"].items()}
    all_hist = {"left_center" if key == "left" else key: decode_column(field)
                for key, field in data["allHist"].items()}
    require(hist["offsets"].shape == (len(coords) + 1,) and hist["offsets"][-1] == len(hist["counts"]),
            "report candidate histograms have bad offsets")
    require(all_hist["offsets"].shape == (rows * columns + 1,)
            and all_hist["offsets"][-1] == len(all_hist["counts"]), "report lacks a whole-tile histogram")
    if expected is not None:
        screen, original_hist = expected
        same(coords, screen["coords"], "report coordinate membership differs from numeric artifact")
        for key in original_hist:
            same(hist[key], original_hist[key], f"report {key} differs from numeric artifact")

    methods = data["methods"]
    selected = data["default_pair"]
    require(len(selected) == 2 and all(0 <= index < len(methods) for index in selected),
            "report has invalid default comparison")
    examples = []
    found = set()
    methods_by_id = {}
    row_index = {}
    for method in methods:
        name = method["id"]
        require(name not in found, "report has duplicate method IDs for one camera")
        found.add(name)
        sample_rows = decode_column(method["indices"])
        require(sample_rows.ndim == 1 and (sample_rows[1:] > sample_rows[:-1]).all()
                and ((sample_rows >= 0) & (sample_rows < len(coords))).all(), "report run has invalid candidate indices")
        row_index[name] = sample_rows
        labels = {key: decode_column(field) for key, field in method["labels"].items()}
        require(all(label.shape == sample_rows.shape for label in labels.values()), "short report class array")
        exact = fit_references.get(name) if fit_references else None
        if exact is not None:
            same(sample_rows, exact["candidate_index"], "report run covers different candidate indices")
            for key, label in labels.items():
                same(label, exact[f"{key}_class"], f"report {key} class differs from the fit archive")
        for family, fields in method["families"].items():
            for key in fields:
                values = report_family_column(method, family, key, methods_by_id, row_index)
                require(values.shape and values.shape[0] == len(sample_rows), "short report fit field")
                if exact is not None:
                    archived_key = f"r2_g{family}_{key[3:]}" if key.startswith("r2_") else f"g{family}_{key}"
                    require(np.array_equal(values, exact[archived_key], equal_nan=True),
                            f"report {family}G {key} differs from fit archive")
        successful = np.flatnonzero(labels["final"] > 0)
        if len(successful):
            row = successful[len(successful) // 2]
            candidate = sample_rows[row]
            family = int(labels["final"][row])
            params = report_family_column(method, str(family), "params", methods_by_id, row_index)[row : row + 1]
            begin, end = hist["offsets"][candidate : candidate + 2]
            archive_counts = hist["counts"][begin:end]
            require(len(archive_counts) > PARAMETER_COUNT[family] and archive_counts.sum() > 0,
                    "report fitted example has an empty histogram")
            x = hist["left_center"][candidate] + np.arange(end - begin)
            model = mixture_density(family, np.repeat(params, len(x), axis=0), x)
            require(np.isfinite(model).all() and model.max() > 0, "cannot reconstruct report example density")
            examples.append({"method": name, "local_row_column": coords[candidate].tolist(),
                             "model": family, "histogram_samples": int(archive_counts.sum())})
        methods_by_id[name] = method
    require(not fit_references or fit_references.keys() <= found, f"report lacks an expected {sensor} comparison run")
    trials = verify_report_pilots(data.get("pilots", []), coords, split, hist, pilot_references)
    return {"methods": len(methods), "candidate_coordinates": len(coords), "verified_examples": examples,
            "verified_trial_examples": trials}


def verify_report(path, sensor=None, expected=None, fit_references=None, pilot_references=None):
    parser = ReportParser()
    parser.feed(path.read_text())
    parser.close()
    required = {"c4", "c5", "methods", "rounds", "explorer-c4", "explorer-c5", "data-c4", "data-c5"}
    require(required <= parser.ids, "report is missing comparison or per-pixel explorer sections")
    for link in parser.links:
        url = urlsplit(link)
        if url.scheme or url.netloc:
            continue
        if url.path:
            require((path.parent / unquote(url.path)).is_file(), "report contains a broken relative file link")
        elif url.fragment:
            require(unquote(url.fragment) in parser.ids, "report contains a broken internal anchor")
    summaries = {}
    for name in PAPER_INPUTS:
        unpacked = gzip.decompress(base64.b64decode(parser.payloads[f"data-{name}"].strip(), validate=True))
        data = json.loads(unpacked)
        references = (expected, fit_references, pilot_references) if name == sensor else (None, None, None)
        summaries[name] = verify_report_payload(data, name, *references)
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", choices=PAPER_INPUTS)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--run", type=Path, action="append", default=[])
    parser.add_argument("--manifest", type=Path, help="override recorded relative manifest location")
    parser.add_argument("--tile", type=Path, help="override original FITS tile metadata location")
    parser.add_argument("--raw", type=Path, help="override recorded raw FITS stack location")
    parser.add_argument("--fits-source", type=Path, help="sample original FITS frames against the raw tile")
    parser.add_argument("--paper", action="store_true", help="enforce historical paper tiles and full frame counts")
    parser.add_argument("--full-round", action="store_true",
                        help="require one archive for each fitter covering all candidates in all three families")
    parser.add_argument("--expect-policy", type=Path, help="require the same externally frozen policy on every supplied run")
    parser.add_argument("--expect-refinement-scope", choices=("all", "development", "heldout"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--telemetry", type=Path, action="append", default=[],
                        help="verify recorded GNU time and available NVIDIA telemetry in each stage directory")
    parser.add_argument("--report-run", action="append", default=[], metavar="ID=DIR",
                        help="compare one report run to its fit archive, scoped to --sensor")
    parser.add_argument("--report-pilot", action="append", default=[], metavar="ID=DIR",
                        help="compare one development trial to its archive, scoped to --sensor")
    args = parser.parse_args(argv)
    if args.prepared is not None and not args.sensor:
        parser.error("--prepared requires --sensor")
    if not args.prepared and (args.run or args.sensor or args.manifest or args.tile or args.raw or args.fits_source
                              or args.paper or args.full_round or args.report_run or args.report_pilot
                              or args.expect_policy or args.expect_refinement_scope
                              or not (args.report or args.telemetry)):
        parser.error("supply --prepared with --sensor, --report, or --telemetry")
    if (args.report_run or args.report_pilot) and not args.report:
        parser.error("--report-run and --report-pilot need --report")
    if (args.expect_policy or args.expect_refinement_scope) and not args.run:
        parser.error("refinement policy and scope checks require --run")
    result = {}
    screen_reference = None
    try:
        if args.prepared is not None:
            _, screen, hist, summary = verify_prepared(
                args.prepared, args.sensor, args.paper, args.manifest, args.tile, args.raw, args.fits_source,
            )
            result["prepared"] = summary
            result["runs"] = [verify_fit(path, args.prepared, args.sensor, screen, hist, args.paper) for path in args.run]
            if args.expect_policy:
                frozen_sha = sha256(args.expect_policy)
                frozen_policy = json.loads(args.expect_policy.read_text())
                for path, run in zip(args.run, result["runs"], strict=True):
                    config = read_metadata(path).get("refinement_config", {})
                    require(run.get("policy_sha256") == frozen_sha and config.get("policy") == frozen_policy,
                            "run differs from the externally frozen refinement policy")
            if args.expect_refinement_scope:
                require(all(run.get("refinement_scope") == args.expect_refinement_scope for run in result["runs"]),
                        "run used a different refinement scope")
            if args.full_round:
                require(len(result["runs"]) == len(ROUND_BACKENDS)
                        and {run["backend"] for run in result["runs"]} == ROUND_BACKENDS,
                        "full round requires one archived run for each of the three fitters")
                require(all(run["pixel_split"] == "all" and run["candidate_count"] == summary["fitted_candidates"]
                            and tuple(run["models"]) == tuple(PARAMETER_COUNT)
                            for run in result["runs"]), "full round omitted candidate pixels or a fit family")
                require(len({run["fit_split"] for run in result["runs"]}) == 1,
                        "full-round fitters used different frame partitions")
            screen_reference = screen, hist
        if args.report is not None:
            fit_references = {}
            for argument in args.report_run:
                name, separator, directory = argument.partition("=")
                require(separator and name and directory, "expected --report-run ID=DIR")
                fit_references[name] = read_arrays(Path(directory) / "fits.npz")
            pilot_references = {}
            for argument in args.report_pilot:
                name, separator, directory = argument.partition("=")
                require(separator and name and directory, "expected --report-pilot ID=DIR")
                path = Path(directory)
                metadata = read_metadata(path)
                require(metadata["sensor"] == args.sensor and metadata["prepared_metadata_sha256"]
                        == sha256(args.prepared / "metadata.json"), "report trial refers to a different source tile")
                require(sha256(path / "trial.npz") == metadata["trial_sha256"], "trial archive digest mismatch")
                pilot_references[name] = read_arrays(path / "trial.npz"), metadata
            result["report"] = verify_report(args.report, args.sensor, screen_reference, fit_references, pilot_references)
        if args.telemetry:
            result["telemetry"] = [verify_telemetry(path) for path in args.telemetry]
    except VerificationError as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        return 1
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"Could not read the expected artifact format ({type(error).__name__})", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
