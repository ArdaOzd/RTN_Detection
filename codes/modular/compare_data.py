"""Build the common screening and histogram inputs from an ordered raw tile."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Protocol

import numpy as np

from rtn.runtime import single_native_thread

from .anderson_darling import DEFAULT_DITHER_SEED, DitheredAD
from .cluster import active_scheduler, allocation, cpu_capacity
from .npy import npy_layout, open_frames
from .stage_resources import Resources


PAPER_TILES = {"c4": (999, (0, 0)), "c5": (10000, (256, 256))}
BIN_WIDTH_ADU = 1.0
CLIP_MULTIPLIER = 10.0


class ClassifierRun(Protocol):
    def classify(self, traces: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return one score and one selection per row of the read-only, centered block.

        Invalid rows may contain nonfinite values. Preparation discards their scores and selections.
        """
        ...

    def metadata(self) -> dict:
        """Return the JSON-serializable settings after the final block."""
        ...


class Classifier(Protocol):
    @property
    def name(self) -> str:
        """Identify the screening method in the prepared metadata."""
        ...

    def start(self, n_frames: int) -> ClassifierRun:
        """Start a fresh tile run receiving consecutive blocks in row-major pixel order."""
        ...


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


def _block_ranges(n_pixels, block_pixels, workers, classifier):
    """Partition whole blocks so each worker can use a single consecutive RNG stream."""
    starts = range(0, n_pixels, block_pixels)
    if workers == 1 or len(starts) == 1 or type(classifier) is not DitheredAD or classifier.dither_seed is None:
        return [starts]
    capacity = allocation() if active_scheduler() else cpu_capacity()
    count = min(workers, len(starts), capacity)
    return [starts[i * len(starts) // count:(i + 1) * len(starts) // count] for i in range(count)]


def _run_ranges(operation, ranges):
    """The calling thread processes the first range and shares only disjoint output slices."""
    if len(ranges) == 1:
        return [operation(ranges[0])]
    with single_native_thread(), ThreadPoolExecutor(max_workers=len(ranges) - 1) as pool:
        pending = [pool.submit(operation, part) for part in ranges[1:]]
        first = operation(ranges[0])
        return [first, *(future.result() for future in pending)]


def prepare(raw, sensor, out, *, frame_manifest=None, source_metadata=None, dither_seed=DEFAULT_DITHER_SEED,
            split_seed=20261211, clip_scale="pixel", block_pixels=256, force_all=False,
            allow_nonpaper=False, classifier: Classifier | None = None, origin_yx=None, record_paths=True,
            raw_layout="auto", workers=1):
    """Prepare a tile and retain reconstructable traces and grids.

    When supplying a classifier, configure its seed on the classifier itself.
    An explicit origin identifies the tile's top-left pixel in full-sensor coordinates.
    Set record_paths=False to keep input digests without recording input locations.
    Workers include the caller. Only seeded, built-in AD screening can split its stream.
    Each worker holds one block at a time and reads the same read-only stack.
    """
    raw, out = Path(raw), Path(out)
    frame_manifest = Path(frame_manifest) if frame_manifest is not None else None
    source_metadata = Path(source_metadata) if source_metadata is not None else None
    if sensor not in PAPER_TILES or clip_scale not in {"pixel", "tile"} or block_pixels < 1:
        raise ValueError("Choose a supported sensor and clip scale and a positive block size")
    if type(workers) is not int or workers < 1:
        raise ValueError("Preparation workers must be a positive integer")
    if classifier is None:
        classifier = DitheredAD(dither_seed=dither_seed)
    elif dither_seed != DEFAULT_DITHER_SEED:
        raise ValueError("Set the dither seed on the supplied classifier")
    input_details = read_json(source_metadata) if source_metadata else {}
    out.mkdir(parents=True, exist_ok=True)
    metadata_path = out / "metadata.json"
    if metadata_path.exists():
        raise FileExistsError("Prepared output already has a completion record")

    with Resources() as usage:
        raw_layout = npy_layout(raw, raw_layout)
        if not allow_nonpaper and raw_layout != "frames-first":
            raise ValueError("Paper input requires frame-first storage")
        stack = open_frames(raw, raw_layout)
        n_frames, height, width = stack.shape
        expected, paper_origin = PAPER_TILES[sensor]
        if not allow_nonpaper and (stack.shape != (expected, 256, 256) or frame_manifest is None):
            raise ValueError("Paper input requires the complete 256 by 256 stack and an ordered frame manifest")
        if origin_yx is None:
            origin_yx = (0, 0) if allow_nonpaper and not input_details else paper_origin
        origin = np.asarray(origin_yx)
        last_index = np.iinfo(np.int32).max - np.array([height - 1, width - 1])
        if (origin.shape != (2,) or origin.dtype.kind not in "iu"
                or np.any(origin < 0) or np.any(origin > last_index)):
            raise ValueError("Tile origin must be a nonnegative integer (row, column) within int32 coordinates")
        if not allow_nonpaper and tuple(origin) != paper_origin:
            raise ValueError("Paper input requires the original tile origin")
        origin = origin.astype(np.int32)
        if input_details and (
            input_details.get("sensor") != sensor
            or input_details.get("shape_fyx") != list(stack.shape)
            or input_details.get("dtype") != stack.dtype.str
            or input_details.get("active_origin_yx") != origin.tolist()
        ):
            raise ValueError("Ingest metadata does not match the requested raw stack")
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
        # Both supported layouts keep rows and columns adjacent in pixel order.
        traces = stack.reshape(n_frames, n_pixels).T
        frame_test = frame_holdout(n_frames)
        screening = classifier.start(n_frames)
        is_ad = isinstance(classifier, DitheredAD)
        score_key, mask_key, screen_component = (
            ("ad", "ad_mask", "anderson_darling") if is_ad else ("screen_score", "screen_mask", "classifier")
        )
        stats = {name: np.empty(n_pixels, dtype=np.float64) for name in
                 (score_key, "median", "rms", "centered_rms", "centered_median")}
        validity = np.zeros(n_pixels, dtype=bool)
        clip_count = np.zeros(n_pixels, dtype=np.uint32)
        classifier_score = stats[score_key]
        median = stats["median"]
        rms = stats["rms"]
        ranges = _block_ranges(n_pixels, block_pixels, workers, classifier)
        # A global historical C4 width requires a separate statistics pass.
        tile_width = None
        if clip_scale == "tile":
            def compute_rms(starts):
                for start in starts:
                    section = slice(start, start + block_pixels)
                    block = np.ascontiguousarray(traces[section], dtype=np.float64)
                    rms[section] = block.std(axis=1, ddof=1)

            _run_ranges(compute_rms, ranges)
            finite_rms = rms[np.isfinite(rms)]
            if not len(finite_rms):
                raise ValueError("The tile contains no finite pixel variance")
            tile_width = CLIP_MULTIPLIER * np.median(finite_rms)
            usage.mark("tile_scale")

        all_left = np.empty(n_pixels, dtype=np.float64)
        all_counts = [None] * n_pixels
        tests = [None] * n_pixels
        screen_mask = np.zeros(n_pixels, dtype=bool)
        candidate_mask = np.zeros(n_pixels, dtype=bool)

        def screen_and_bin(starts):
            run = screening if starts.start == 0 else classifier.start(n_frames, first_pixel=starts.start)
            times = {}
            for start in starts:
                t = perf_counter()
                section = slice(start, start + block_pixels)
                block = np.array(traces[section], dtype=np.float64, order="C", copy=True)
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
                block.flags.writeable = False
                valid.flags.writeable = False
                score, proposed = run.classify(block, valid)
                if np.shape(score) != valid.shape or np.shape(proposed) != valid.shape:
                    raise ValueError("The classifier must return one score and one selection per trace")
                classifier_score[section] = np.where(valid, score, np.nan)
                screened = valid & np.asarray(proposed, dtype=bool)
                selected = valid if force_all else screened
                screen_mask[section] = screened
                candidate_mask[section] = selected
                times[screen_component] = times.get(screen_component, 0.0) + perf_counter() - t

                t = perf_counter()
                for pixel, row in enumerate(block, start):
                    if validity[pixel]:
                        holdout = frame_test if candidate_mask[pixel] else None
                        all_left[pixel], all_counts[pixel], tests[pixel] = make_histogram(row, holdout)
                    else:
                        all_left[pixel] = np.nan
                        all_counts[pixel] = np.empty(0, dtype=np.uint32)
                times["histogram"] = times.get("histogram", 0.0) + perf_counter() - t
            return times

        worker_times = _run_ranges(screen_and_bin, ranges)
        usage.mark("screen_and_bin")
        times = worker_times[0]
        if len(ranges) > 1:
            # The component intervals overlap across threads. Report their shared wall time once.
            times = {"parallel_screen_and_bin": usage.stages["screen_and_bin"]["wall_seconds"]}

        coords = np.argwhere(candidate_mask.reshape(height, width)).astype(np.int32)
        pixel_rng = np.random.Generator(np.random.PCG64(split_seed))
        pixels_heldout = pixel_rng.random((height, width)) < 0.20
        selected = np.flatnonzero(candidate_mask)
        candidate_counts = [all_counts[i] for i in selected]
        test_counts = [tests[i] for i in selected]
        hist = pack_histograms(all_left[candidate_mask], candidate_counts)
        hist["test_counts"] = np.concatenate(test_counts) if test_counts else np.empty(0, dtype=np.uint32)
        hist["train_counts"] = hist["counts"] - hist["test_counts"]
        save_npz(out / "hist.npz", hist)
        save_npz(out / "all_hist.npz", pack_histograms(all_left, all_counts))
        save_npz(out / "screen.npz", {
            **{name: array.reshape(height, width) for name, array in stats.items()},
            mask_key: screen_mask.reshape(height, width),
            "candidate_mask": candidate_mask.reshape(height, width),
            "valid_trace": validity.reshape(height, width),
            "clipped_sample_count": clip_count.reshape(height, width),
            "coords": coords,
            "sensor_coords": coords + origin,
            "split": pixels_heldout[candidate_mask.reshape(height, width)].astype(np.uint8),
            "frame_test_mask": frame_test,
        })
        usage.mark("write_artifacts")

        classifier_parameters = screening.metadata()
        screen_selected_count = int(screen_mask.sum())
        ad_metadata = {}
        if is_ad:
            ad_metadata = {
                "dither_seed": classifier_parameters["dither_seed"],
                "dither_rng": classifier_parameters["dither_rng"],
                "ad_critical": classifier_parameters["critical_values"],
                "ad_threshold": classifier_parameters["threshold"],
                "ad_reject_count": screen_selected_count,
            }
        meta = {
            "schema_version": 1,
            "sensor": sensor,
            "frame_count": n_frames,
            "shape": list(stack.shape),
            "dtype": stack.dtype.str,
            "origin": origin.tolist(),
            "coordinate_order": "zero-based row, column",
            "raw": relative(raw, out) if record_paths else None,
            "raw_sha256": raw_sha,
            "ordered_frame_manifest": relative(frame_manifest, out) if record_paths else None,
            "ordered_frame_manifest_sha256": frames_sha,
            "raw_layout": raw_layout,
            "frame_order": input_details.get("order", "raw array axis two as supplied"
                                             if raw_layout == "frames-last" else "raw array axis zero as supplied"),
            "source_metadata": relative(source_metadata, out) if record_paths else None,
            "source_metadata_sha256": digest(source_metadata) if source_metadata else None,
            "overscan": input_details.get("overscan"),
            "classifier": {
                "name": classifier.name,
                "parameters": classifier_parameters,
                "score_key": score_key,
                "mask_key": mask_key,
                "selected_count": screen_selected_count,
            },
            **ad_metadata,
            "force_all": force_all,
            "candidate_count": len(coords),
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
        if workers > 1:
            meta["workers"] = len(ranges)
            meta["requested_workers"] = workers
            meta["component_worker_seconds"] = worker_times
        save_json(metadata_path, meta)
    return meta
