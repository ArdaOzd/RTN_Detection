"""Rebuild aligned training and held-out histograms from the two paper tiles."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .anderson_darling import DEFAULT_DITHER_SEED, DitheredAD
from .compare_data import (
    CLIP_MULTIPLIER, PAPER_TILES, digest, frame_holdout, make_histogram, pack_histograms, read_json,
)
from .npy import open_frames


@dataclass(frozen=True)
class _PaperBlock:
    shape: tuple[int, int, int]
    test_frames: int
    reject_count: int
    threshold: float
    raw_sha256: str
    manifest_sha256: str
    screen_sha256: str
    folder: str
    exposure_s: float
    measured_sensor_temperature_c: tuple[float, float]
    cooler_setpoint_c: float


# Frozen results/singular/prepared/{c4,c5}/metadata.json and the corresponding
# acquisition inventory. Do not accept replacement hashes from a supplied run.
_PAPER = {
    "c4": _PaperBlock(
        (PAPER_TILES["c4"][0], 256, 256), 199, 14432, 1.088,
        "aa45e8d7598a91992b212d676ba09a005f999860abdfec3f4b871931549ee450",
        "7d1a44a2519ab176fed42e21413e96404a962a3894a8efcddc0d7c7eb8c9201e",
        "8804848353c10bd455fd8c19c11537b1301a63a675394cf2acddbc969eebaa4a",
        "20240328_152543", 0.01, (-9.88525772095, -9.88305950165), -10,
    ),
    "c5": _PaperBlock(
        (PAPER_TILES["c5"][0], 256, 256), 2000, 14526, 1.092,
        "6740bf6f911f682daed1c4c9203ae5bbf291118f8f94e1b84b21f18b442c02e3",
        "f45550e53020049f02b3eafd70e1e3d310fa92ac7de5a7580ccd722b660d43cd",
        "1498d791fd6507667de33d8486df99a75acc723b462b6a3ed5d7de9b0084a24d",
        "20241223_034059", 5.0, (-20.0235805511, -19.9554634094), -20,
    ),
}


def _verified_inputs(camera, raw, prepared):
    ref = _PAPER[camera]
    manifest = raw.with_name("frames.jsonl")
    screen_path = prepared / "screen.npz"
    metadata_path = prepared / "metadata.json"
    for path in (raw, manifest, screen_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {camera} paper block input: {path.name}")
    frozen = read_json(metadata_path)
    expected = dict(
        sensor=camera, shape=list(ref.shape), frame_count=ref.shape[0], dtype="<u2",
        origin=list(PAPER_TILES[camera][1]), invalid_trace_count=0, force_all=False,
        ad_reject_count=ref.reject_count, candidate_count=ref.reject_count, ad_threshold=ref.threshold,
        clip_scale="pixel", clip_multiplier=CLIP_MULTIPLIER, dither_seed=DEFAULT_DITHER_SEED,
        raw_sha256=ref.raw_sha256, ordered_frame_manifest_sha256=ref.manifest_sha256,
    )
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise ValueError(f"{camera} frozen metadata mismatch for {key}")
    if frozen["artifact_sha256"]["screen.npz"] != ref.screen_sha256:
        raise ValueError(f"{camera} frozen metadata mismatch for screen.npz")
    for path, sha in ((manifest, ref.manifest_sha256), (screen_path, ref.screen_sha256), (raw, ref.raw_sha256)):
        if digest(path) != sha:
            raise ValueError(f"{camera} SHA-256 mismatch for {path.name}")
    with manifest.open() as stream:
        if sum(bool(line.strip()) for line in stream) != ref.shape[0]:
            raise ValueError("Ordered manifest frame count mismatch")
    stack = open_frames(raw, "frames-first")
    if stack.shape != ref.shape or stack.dtype.str != frozen["dtype"]:
        raise ValueError("Raw stack shape or dtype mismatch")
    with np.load(screen_path, allow_pickle=False) as screen:
        test = screen["frame_test_mask"]
        if (test.dtype != bool or test.sum() != ref.test_frames
                or not np.array_equal(test, frame_holdout(len(stack)))):
            raise ValueError("Frozen frame split differs from the paper holdout")
        reject = screen["ad_mask"]
        if (reject.shape != stack.shape[1:] or reject.dtype != bool or reject.sum() != ref.reject_count
                or not np.array_equal(reject, screen["ad"] > ref.threshold)
                or not np.array_equal(reject, screen["candidate_mask"])
                or not screen["valid_trace"].all()):
            raise ValueError("Frozen full-tile AD screen mismatch")
    return stack, test, reject, digest(metadata_path)


def load_inputs(camera: str, raw: Path, prepared: Path, pilot: bool) -> tuple[dict[str, np.ndarray], dict]:
    """Keep the original screen for comparison and learn all transforms on training frames.

    Pixel IDs are tile-local, row-major. The pilot takes the central four rows
    with their original pixel IDs and position in the training-only AD stream.
    """
    camera = camera.lower()
    if camera not in _PAPER:
        raise ValueError("Choose c4 or c5")
    ref = _PAPER[camera]
    stack, test, reject, metadata_sha = _verified_inputs(camera, Path(raw), Path(prepared))
    frames, height, width = stack.shape
    first, stop = (height // 2 - 2, height // 2 + 2) if pilot else (0, height)
    pixels = np.arange(first * width, stop * width, dtype=np.int32)
    train_frames = frames - ref.test_frames
    classifier = DitheredAD().start(train_frames, first_pixel=first * width)
    train_reject = np.empty(len(pixels), dtype=bool)
    clipped = np.empty(len(pixels), dtype=np.uint32)
    test_clipped = 0
    left = np.empty(len(pixels), dtype=np.float64)
    totals, tests = [], []
    for row in range(first, stop):
        start = (row - first) * width
        section = slice(start, start + width)
        # Copy one complete row of traces so the mapped stack remains untouched.
        block = np.array(stack[:, row, :].T, order="C", copy=True)
        training = np.ascontiguousarray(block[:, ~test], dtype=np.float64)
        median = np.median(training, axis=1, keepdims=True)
        limit = CLIP_MULTIPLIER * training.std(axis=1, ddof=1, keepdims=True)
        outside = np.abs(block - median) > limit
        train_outside = outside[:, ~test]
        clipped[section] = train_outside.sum(axis=1)
        test_clipped += int(outside[:, test].sum())
        training -= median
        training[train_outside] = 0.0
        _, train_reject[section] = classifier.classify(training, np.ones(width, dtype=bool))

        # Only histogramming needs the nearest integer raw ADU. A median of
        # k + 0.5 maps to k + 1, but the centered bin positions retain that half.
        np.copyto(block, np.floor(median + 0.5).astype(block.dtype), where=outside)
        for col, trace in enumerate(block):
            low, total, held = make_histogram(trace, test)
            left[start + col] = low - median[col, 0]
            totals.append(total)
            tests.append(held)

    packed = pack_histograms(left, totals)
    held = np.concatenate(tests)
    train = packed["counts"] - held
    offsets = packed["offsets"]
    for counts, expected in ((train, train_frames), (held, ref.test_frames)):
        if not np.all(np.add.reduceat(counts, offsets[:-1], dtype=np.int64) == expected):
            raise ValueError("Histogram counts did not conserve the frame split")
    frozen_reject = reject[first:stop].ravel()
    data = dict(pixel=pixels, reject=frozen_reject, train_reject=train_reject, clipped=clipped,
                left=left, offsets=offsets, train=train, test=held)
    metadata = dict(
        camera=camera, shape=list(stack.shape), origin=list(PAPER_TILES[camera][1]),
        acquisition=dict(
            image_folder=ref.folder, exposure_s=ref.exposure_s, exposure_coverage="all frames",
            measured_sensor_temperature_c=list(ref.measured_sensor_temperature_c),
            cooler_setpoint_c=ref.cooler_setpoint_c, temperature_coverage="first and last FITS only",
        ),
        raw_sha256=ref.raw_sha256, ordered_frame_manifest_sha256=ref.manifest_sha256,
        screen_sha256=ref.screen_sha256, metadata_sha256=metadata_sha,
        pilot=pilot, row_range=[first, stop], row_convention="tile-local, zero-based, stop exclusive",
        frame_count=frames, train_frames=train_frames, test_frames=ref.test_frames,
        frame_split_rule="Last floor(n/5) frames of each of five contiguous blocks in saved manifest order",
        frozen_ad_threshold=ref.threshold, frozen_tile_reject_count=ref.reject_count,
        frozen_reject_count=int(frozen_reject.sum()), train_reject_count=int(train_reject.sum()),
        train_ad=classifier.metadata(), train_clipped=int(clipped.sum()), test_clipped=test_clipped,
        clip_multiplier=CLIP_MULTIPLIER,
        clip_rule="Both sets use training median and sample SD (ddof=1). Replace strictly outside ±10 SD "
                  "with centered zero for AD and nearest raw integer ADU (half ties upward) for counts.",
        bin_width_adu=1.0,
        bin_rule="Undithered integer raw ADU minus exact training median. Shared support includes held-out tails.",
    )
    return data, metadata


def all_frames(camera, raw, prepared):
    """Use the original all-frame histograms and exact AD decisions for descriptive fits."""
    ref = _PAPER[camera]
    stack, _, reject, meta_sha = _verified_inputs(camera, raw, prepared)
    archive = prepared / "all_hist.npz"
    sha = {"c4": "e7394e5fd4fa751b9b36bdaa16821fd51ca5c16783cd8b87c11e337fd62e9439",
           "c5": "2556de18b97bc0be3935169b8759a9d2b98bf099dc311ed8f429622cd0e6a252"}[camera]
    if digest(archive) != sha:
        raise ValueError("Frozen histogram identity mismatch")
    with np.load(archive, allow_pickle=False) as hist, np.load(prepared / "screen.npz", allow_pickle=False) as screen:
        counts, offsets = hist["counts"], hist["offsets"]
        if not (np.add.reduceat(counts, offsets[:-1]) == len(stack)).all():
            raise ValueError("Missing frames")
        data = dict(pixel=np.arange(reject.size), reject=reject.ravel(), train_reject=reject.ravel(),
                    median=screen["median"].ravel(), left=hist["left_center"], offsets=offsets,
                    train=counts, test=counts, clipped=screen["clipped_sample_count"].ravel())
    meta = dict(camera=camera, origin=list(PAPER_TILES[camera][1]), shape=list(stack.shape),
                raw_sha256=ref.raw_sha256, ordered_frame_manifest_sha256=ref.manifest_sha256,
                screen_sha256=ref.screen_sha256, metadata_sha256=meta_sha, all_hist_sha256=sha,
                frame_count=len(stack), train_frames=len(stack), test_frames=0,
                pilot=False, frozen_reject_count=int(reject.sum()), clipped=int(data["clipped"].sum()),
                acquisition=dict(image_folder=ref.folder, exposure_s=ref.exposure_s,
                                 exposure_coverage="all frames", temperature_coverage="first and last FITS only",
                                 measured_sensor_temperature_c=list(ref.measured_sensor_temperature_c),
                                 cooler_setpoint_c=ref.cooler_setpoint_c),
                scoring="Same full histogram used for fitting and residuals. Descriptive only.")
    return data, meta
