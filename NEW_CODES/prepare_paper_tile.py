"""Read the original paper tile into an ordered NumPy stack on a compute node."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits


TILE_SIZE = 256
PAPER_INPUTS = {"c4": (999, 0), "c5": (10_000, 256)}


def read_tile(path: Path, origin: int) -> tuple[np.ndarray, str | None]:
    stop = origin + TILE_SIZE
    with fits.open(path, memmap=True) as hdus:
        hdu = hdus[1]
        if len(hdu.shape) != 2 or min(hdu.shape) < stop:
            raise ValueError(f"Invalid image dimensions in {path.name}")
        tile = hdu.section[origin:stop, origin:stop]
        date_obs = hdu.header.get("DATE-OBS") or hdus[0].header.get("DATE-OBS")
        if not isinstance(date_obs, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?", date_obs
        ):
            date_obs = None
        return np.array(tile, dtype=tile.dtype.newbyteorder("="), copy=True), date_obs


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(sensor: str, source: Path, output: Path, workers: int) -> dict:
    expected_frames, origin = PAPER_INPUTS[sensor]
    files = [Path(path) for path in glob.glob(str(source / "*.fits"))]
    if len(files) != expected_frames or len(set(files)) != expected_frames:
        raise ValueError(f"Expected {expected_frames} unique {sensor.upper()} frames, found {len(files)}")

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".prepare-") as stage:
        staged = Path(stage)
        array_file = staged / "raw.npy"
        manifest = staged / "frames.jsonl"
        metadata = staged / "tile.json"
        read = partial(read_tile, origin=origin)
        first, _ = read(files[0])
        shape = (expected_frames, TILE_SIZE, TILE_SIZE)
        stack = np.lib.format.open_memmap(array_file, mode="w+", dtype=first.dtype, shape=shape)
        with ProcessPoolExecutor(max_workers=workers) as pool, manifest.open("w") as handle:
            for index, (path, (tile, date_obs)) in enumerate(zip(files, pool.map(read, files, chunksize=4), strict=True)):
                if tile.dtype != first.dtype or tile.shape != first.shape:
                    raise ValueError(f"Inconsistent image tile in {path.name}")
                stack[index] = tile
                frame = {"index": index, "name": path.name, "bytes": path.stat().st_size, "date_obs": date_obs}
                handle.write(json.dumps(frame) + "\n")
        stack.flush()
        if not np.array_equal(stack[0], first, equal_nan=True):
            raise ValueError("The staged stack did not retain the first decoded frame")
        del stack

        details = {
            "sensor": sensor,
            "shape_fyx": shape,
            "dtype": first.dtype.str,
            "source_acquisition": source.name,
            "source_hdu": 1,
            "source_rows_stop_exclusive": [origin, origin + TILE_SIZE],
            "source_columns_stop_exclusive": [origin, origin + TILE_SIZE],
            "active_origin_yx": [origin, origin],
            "order": "native acquisition directory glob order, as in the paper notebooks",
            "overscan": "C4 right-edge overscan lies outside the tile" if sensor == "c4" else "C5 HDU 1 section",
            "preprocessing": "FITS physical values; no numerical preprocessing",
            "frames_sha256": sha256(manifest),
            "raw_npy_sha256": sha256(array_file),
        }
        metadata.write_text(json.dumps(details, indent=2) + "\n")
        for path in (array_file, manifest, metadata):
            path.replace(output / path.name)
    return details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", choices=PAPER_INPUTS, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    details = prepare(args.sensor, args.source_dir, args.out, args.workers)
    print(json.dumps(details), flush=True)


if __name__ == "__main__":
    main()
