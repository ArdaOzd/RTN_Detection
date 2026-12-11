"""Probe acquisition header timing evidence and lossless raw-stack compression."""

import argparse
import gzip
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, time
from functools import partial
from pathlib import Path
from time import perf_counter

from astropy.io import fits


TIME_KEYS = (
    "DATE-OBS", "DATE-BEG", "MJD-OBS", "MJD-BEG", "JD-OBS", "DATE-AVG", "TIME-OBS",
    "FRAME", "FRAMENO", "FRAMEID", "FRAMENUM", "IMGNUM", "DATE",
)
SAMPLE_BYTES = 16 * 1024**2
FITS_TIME = re.compile(r"(\d{1,2}):(\d{1,2}):(\d{1,2})([.,]\d+)?(Z|[+-]\d{2}:?\d{2})?")


def timing_evidence(directory, manifest):
    with manifest.open() as handle:
        names = [json.loads(line)["name"] for line in handle]
    positions = [0, len(names) // 4, len(names) // 2, 3 * len(names) // 4, len(names) - 1]
    values = {key: [] for key in TIME_KEYS}
    for index in positions:
        with fits.open(directory / names[index], memmap=True) as hdus:
            for key, captures in values.items():
                value = hdus[1].header.get(key, hdus[0].header.get(key))
                if isinstance(value, (str, float, int)):
                    captures.append(value)
    return {
        key: {"present": len(captures), "distinct": len(set(captures)),
              "types": sorted({type(value).__name__ for value in captures})}
        for key, captures in values.items()
    }


def compression_evidence(path):
    size = path.stat().st_size
    width = min(SAMPLE_BYTES, size // 3)
    sample = bytearray()
    with path.open("rb") as handle:
        for offset in (0, (size - width) // 2, size - width):
            handle.seek(offset)
            sample.extend(handle.read(width))
    start = perf_counter()
    compressed = gzip.compress(sample, compresslevel=3, mtime=0)
    compression_seconds = perf_counter() - start
    start = perf_counter()
    if gzip.decompress(compressed) != sample:
        raise ValueError("gzip did not round-trip the raw stack sample")
    return {
        "raw_stack_bytes": size,
        "sample_bytes": len(sample),
        "compressed_sample_bytes": len(compressed),
        "compressed_fraction": len(compressed) / len(sample),
        "compression_seconds": compression_seconds,
        "decompression_seconds": perf_counter() - start,
        "level": 3,
        "roundtrip_verified": True,
    }


def exposure_timestamp(name, directory):
    with fits.open(directory / name, memmap=True) as hdus:
        observed_date = hdus[1].header.get("DATE-OBS") or hdus[0].header.get("DATE-OBS")
        observed_time = hdus[1].header.get("TIME-OBS") or hdus[0].header.get("TIME-OBS")
    if not isinstance(observed_date, str):
        return None
    observed_date = observed_date.strip()
    try:
        if "T" in observed_date or " " in observed_date:
            return datetime.fromisoformat(observed_date).isoformat()
        if isinstance(observed_time, str):
            match = FITS_TIME.fullmatch(observed_time.strip())
            if match:
                hours, minutes, seconds, fraction, zone = match.groups()
                normalized = f"{hours:0>2}:{minutes:0>2}:{seconds:0>2}{fraction or ''}{zone or ''}"
                return datetime.combine(date.fromisoformat(observed_date), time.fromisoformat(normalized)).isoformat()
    except ValueError:
        return None
    return None


def capture_chronology(directory, manifest, output, workers):
    body = manifest.read_bytes()
    original_rows = [json.loads(line) for line in body.splitlines()]
    names = [row["name"] for row in original_rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        dates = list(pool.map(partial(exposure_timestamp, directory=directory), names, chunksize=16))
    observations = [
        {"index": row["index"], "name": row["name"], "date_obs": stamp}
        for row, stamp in zip(original_rows, dates, strict=True)
    ]
    evidence = {"source_frame_manifest_sha256": hashlib.sha256(body).hexdigest(),
                "source_keys": ["DATE-OBS", "TIME-OBS"], "observations": observations}
    pending = output.with_suffix(".staging")
    pending.write_text(json.dumps(evidence, separators=(",", ":")) + "\n")
    pending.replace(output)
    timestamps = [stamp for stamp in dates if stamp is not None]
    return {"frames": len(dates), "normalized_timestamps": len(timestamps), "distinct_timestamps": len(set(timestamps))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", choices=("c4", "c5"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--chronology", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.chronology is not None:
        result = capture_chronology(args.source, args.input / "frames.jsonl", args.chronology, args.workers)
        print(json.dumps({"sensor": args.sensor, **result}), flush=True)
        return
    print(json.dumps({
        "sensor": args.sensor,
        "sampled_header_count": 5,
        "header_evidence": timing_evidence(args.source, args.input / "frames.jsonl"),
        "compression": compression_evidence(args.input / "raw.npy"),
    }), flush=True)


if __name__ == "__main__":
    main()
