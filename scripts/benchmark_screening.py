"""Time ordered FITS decoding and AD screening with the published block limits."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np

from codes.modular.cluster import Config, allocation
from codes.modular.compare_data import digest, prepare, read_json, save_json
from codes.modular.stage_resources import Resources
from rtn.data import _read_frames, plan_groups
from rtn.processing import public_ids
from rtn.tracking import link, track
from scripts.benchmark_blocks import BLOCKS, check_input


def ordered_paths(manifest, directory, count):
    import json
    paths = []
    with manifest.open() as stream:
        for index, line in enumerate(stream):
            item = json.loads(line)
            name = Path(item["name"])
            if item["index"] != index or name.name != item["name"] or name.suffix.lower() not in (".fit", ".fits"):
                raise ValueError("Invalid acquisition order or frame name")
            paths.append(directory / name)
    if len(paths) != count or len(set(paths)) != count:
        raise ValueError("Unexpected or duplicate frames")
    return paths


def compare_arrays(source, frozen, frame_count):
    """Keep byte identity separate from equality of all decisions and fit inputs."""
    report = {}
    for name in ("screen.npz", "hist.npz", "all_hist.npz"):
        with np.load(source / name, allow_pickle=False) as new, np.load(frozen / name, allow_pickle=False) as old:
            if set(new) != set(old):
                raise ValueError("Different prepared fields")
            delta = {}
            for key in old:
                a, b = new[key], old[key]
                if a.shape != b.shape or a.dtype != b.dtype:
                    raise ValueError("Prepared field shape or dtype changed")
                if np.array_equal(a, b, equal_nan=True):
                    continue
                # AD subtracts two terms on the scale of the frame count.
                # Allow small absolute roundoff only in this statistic. Both
                # masks, coordinates, fit inputs and every histogram stay exact.
                if (name, key) != ("screen.npz", "ad") or not np.allclose(
                        a, b, rtol=0, atol=8 * np.spacing(float(frame_count)), equal_nan=True):
                    raise ValueError("Screening differs from the frozen analysis")
                error = np.abs(a - b)
                delta[key] = {"n": int(np.count_nonzero(error > 0)),
                              "max": float(np.nanmax(error)), "dtype_same": True}
            report[name] = {"sha_match": digest(source / name) == digest(frozen / name),
                            "compared": len(old.files), "differences": delta, "extra": [], "missing": []}
    return report


def verify_preparation(camera, reference, output):
    frozen = check_input(reference, camera)
    expected = read_json(frozen / "metadata.json")
    prepared = output / "prepared"
    actual = read_json(prepared / "metadata.json")
    for field in ("sensor", "shape", "origin", "frame_count", "candidate_count", "raw_sha256",
                  "ordered_frame_manifest_sha256", "source_metadata_sha256", "dither_seed",
                  "pixel_split_seed", "ad_threshold", "clip_scale"):
        if actual[field] != expected[field]:
            raise ValueError("Input identity or preparation changed")
    for name in ("screen.npz", "hist.npz", "all_hist.npz"):
        if digest(prepared / name) != actual["artifact_sha256"][name]:
            raise ValueError("A new preparation archive was modified")
    return {"raw_match": True, "candidate_count": actual["candidate_count"],
            "archives": compare_arrays(prepared, frozen, expected["frame_count"])}


def benchmark(camera, directory, reference, output, record, *, retain_paper=False):
    expected = read_json(check_input(reference, camera) / "metadata.json")
    inputs = reference / "inputs" / camera
    manifest, tile = inputs / "frames.jsonl", inputs / "tile.json"
    if digest(manifest) != expected["ordered_frame_manifest_sha256"] or digest(tile) != expected["source_metadata_sha256"]:
        raise ValueError("Paper input metadata mismatch")
    count, origin, candidates = BLOCKS[camera]
    paths = ordered_paths(manifest, directory, count)
    plan = plan_groups([paths], camera, roi=(origin, origin + 256, origin, origin + 256))
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output) as temp, Resources() as usage:
        raw = Path(temp) / "raw.npy"
        start = time.perf_counter()
        # The old paper stack stored integer FITS physical values in this exact
        # order and format. Match its file digest before using any new scores.
        stack = np.lib.format.open_memmap(raw, mode="w+", dtype="<u2", shape=(count, 256, 256))
        _read_frames(plan, stack.transpose(1, 2, 0), slice(0, 256))
        stack.flush()
        del stack
        seconds = time.perf_counter() - start
        record.update(images_read=count, input_s=seconds)
        usage.mark("fits")
        if digest(raw) != expected["raw_sha256"]:
            raise ValueError("Decoded FITS block differs from the original stack")
        if retain_paper:
            # Keep the exact, verified file. Never infer the ordered manifest
            # or paper origin from an independently exported first block.
            paper = output / "paper"
            paper.mkdir(mode=0o700)
            shutil.copyfile(manifest, paper / "frames.jsonl")
            shutil.copyfile(tile, paper / "tile.json")
            raw = raw.rename(paper / "raw.npy")
        start = time.perf_counter()
        result = prepare(raw, camera, output / "prepared", frame_manifest=manifest, source_metadata=tile,
                         dither_seed=expected["dither_seed"], split_seed=expected["pixel_split_seed"],
                         clip_scale=expected["clip_scale"], record_paths=False)
        prep_seconds = time.perf_counter() - start
        record.update(prepare_s=prep_seconds, candidates=result["candidate_count"])
        verified = (result["candidate_count"] == candidates and
                    result["artifact_sha256"] == expected["artifact_sha256"])
        data = {**public_ids(record), "camera": camera, "shape": result["shape"], "origin": result["origin"],
                "raw_sha256": result["raw_sha256"], "candidate_count": result["candidate_count"],
                "ordered_frame_manifest_sha256": result["ordered_frame_manifest_sha256"],
                "dither_seed": result["dither_seed"], "split_seed": result["pixel_split_seed"],
                "fits_seconds": seconds, "preparation_seconds": prep_seconds,
                "components": result["component_wall_seconds"], "resources": usage.summary(),
                "artifact_sha256": result["artifact_sha256"], "matches_reference": verified}
        save_json(output / "screening.json", data)
    save_json(output / "parity.json", {**public_ids(record), **verify_preparation(camera, reference, output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cameras", nargs="+", choices=BLOCKS, default=list(BLOCKS))
    parser.add_argument("--check-only", action="store_true", help="Recheck saved preparations without reading FITS")
    parser.add_argument("--retain-paper", action="store_true",
                        help="Retain the verified raw map and order metadata in the private run directory")
    args = parser.parse_args()
    config = Config.load()
    config.require_allocation(scheduled=True)
    allocation()
    for camera in args.cameras:
        source = config.path(camera.upper() + "_FITS")
        reference = config.path("REFERENCE")
        output = config.location("RESULTS_ROOT", args.output) / camera
        if not reference or (not source and not args.check_only):
            parser.error("Configure the FITS acquisition directories and REFERENCE")
        stage = "verify" if args.check_only else "screen"
        with track(stage, "Separate input decoding and preparation from array verification.",
                   method="dithered-ad", camera=camera, frames=BLOCKS[camera][0], pixels=256 * 256,
                   blocks=1, workload="Prepared array check" if args.check_only else "FITS and screening") as row:
            link(config, row["run_id"], "results", output)
            if args.check_only:
                row["images_read"] = 0
                print(camera, public_ids(row), verify_preparation(camera, reference, output))
            else:
                benchmark(camera, source, reference, output, row, retain_paper=args.retain_paper)


if __name__ == "__main__":
    main()
