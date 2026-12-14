"""Time ordered FITS decoding and AD screening with the published block limits."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from codes.modular.cluster import Config, allocation
from codes.modular.compare_data import digest, prepare, read_json, save_json
from codes.modular.stage_resources import Resources
from rtn.data import _read_frames, plan_groups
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


def benchmark(camera, directory, reference, output):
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
        usage.mark("fits")
        if digest(raw) != expected["raw_sha256"]:
            raise ValueError("Decoded FITS block differs from the original stack")
        start = time.perf_counter()
        result = prepare(raw, camera, output / "prepared", frame_manifest=manifest, source_metadata=tile,
                         dither_seed=expected["dither_seed"], split_seed=expected["pixel_split_seed"],
                         clip_scale=expected["clip_scale"], record_paths=False)
        prep_seconds = time.perf_counter() - start
        verified = (result["candidate_count"] == candidates and
                    result["artifact_sha256"] == expected["artifact_sha256"])
        data = {"camera": camera, "shape": result["shape"], "origin": result["origin"],
                "raw_sha256": result["raw_sha256"], "candidate_count": result["candidate_count"],
                "ordered_frame_manifest_sha256": result["ordered_frame_manifest_sha256"],
                "dither_seed": result["dither_seed"], "split_seed": result["pixel_split_seed"],
                "fits_seconds": seconds, "preparation_seconds": prep_seconds,
                "components": result["component_wall_seconds"], "resources": usage.summary(),
                "artifact_sha256": result["artifact_sha256"], "matches_reference": verified}
        save_json(output / "screening.json", data)
        if not verified:
            raise ValueError("Prepared archives differ from reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cameras", nargs="+", choices=BLOCKS, default=list(BLOCKS))
    args = parser.parse_args()
    config = Config.load()
    config.require_allocation(scheduled=True)
    allocation()
    for camera in args.cameras:
        source = config.path(camera.upper() + "_FITS")
        reference = config.path("REFERENCE")
        if not source or not reference:
            parser.error("Configure the FITS acquisition directories and REFERENCE")
        benchmark(camera, source, reference, config.location("RESULTS_ROOT", args.output) / camera)


if __name__ == "__main__":
    main()
