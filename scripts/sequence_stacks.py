"""Export FEL first-quadrant sequences as lossless (row, column, frame) arrays."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
import warnings

from codes.modular.cluster import Config, allocation
from rtn.processing import public_ids, uuid7
from rtn.runtime import configure_native_environment
from rtn.tracking import link, track

if __name__ == "__main__":
    configure_native_environment()

import numpy as np
import astropy
from astropy.io import fits


worker_id = None
SIDE = 256
BATCH = 64
DTYPE = np.dtype("<u2")


def output_path(directory):
    if not directory.name.endswith("_1q"):
        raise ValueError("Expected a first-quadrant sequence folder")
    return directory.with_name(directory.name + "1b.npy")


def _raise(error):
    raise error


def _folders(root):
    """Group direct children only. A parent can contain hundreds of averages."""
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Invalid input root")
    for folder, dirs, names in os.walk(root, onerror=_raise):
        directory = Path(folder)
        dirs.sort()
        files = tuple(directory / name for name in sorted(names)
                      if Path(name).suffix.lower() in (".fits", ".fit"))
        if len(files) >= 2:
            yield directory, files


def _individual(path):
    # FEL coadds have a floating-point primary image. Individual images
    # have a uint16 primary or an empty primary followed by a RICE image.
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular FITS file")
    with path.open("rb") as stream:
        cards = stream.read(240)
    if cards[:8] != b"SIMPLE  " or cards[80:88] != b"BITPIX  " or cards[160:168] != b"NAXIS   ":
        raise ValueError("Invalid primary FITS header")
    axes = int(cards[170:240].partition(b"/")[0])
    bitpix = int(cards[90:160].partition(b"/")[0])
    if axes == 2 and bitpix == -64:
        return False
    if axes == 0 or (axes == 2 and bitpix == 16):
        return True
    raise ValueError("Unexpected FEL primary image type")


def discover(root):
    for directory, files in _folders(root):
        frames = tuple(p for p in files if _individual(p))
        if len(frames) >= 2:
            yield directory, frames


def _read(path):
    with fits.open(path, memmap=False) as hdus:
        hdu = hdus[1] if hdus[0].header["NAXIS"] == 0 else hdus[0]
        if hdu.header.get("QUADRANT", 1) != 1 or len(hdu.shape) != 2 or min(hdu.shape) < SIDE:
            raise ValueError("Invalid quadrant geometry")
        pixels = hdu.section[:SIDE, :SIDE]
        if pixels.dtype.kind != "u" or pixels.dtype.itemsize != 2:
            raise ValueError("Expected unsigned 16-bit physical pixel values")
        return np.ascontiguousarray(pixels, dtype=DTYPE)


def _digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _verify(path, count, expected):
    stack = np.load(path, mmap_mode="r", allow_pickle=False)
    if (stack.shape != (SIDE, SIDE, count) or stack.dtype != DTYPE
            or stack.offset + stack.nbytes != path.stat().st_size):
        raise ValueError("Unexpected stack format")
    actual = sha256()
    for start in range(0, count, BATCH):
        frames = stack[:, :, start:start + BATCH].transpose(2, 0, 1)
        actual.update(np.ascontiguousarray(frames))
    if actual.digest() != expected.digest():
        raise ValueError("Stack differs from ordered FITS pixels")


def write_stack(directory, files):
    """Verify all bytes in source-frame order before atomic, no-replace publication."""
    dest = output_path(directory)
    if len(files) < 2 or dest.is_symlink() or (dest.exists() and not dest.is_file()):
        raise ValueError("Invalid sequence or destination")
    created = not dest.exists()
    pixels = sha256()
    started = perf_counter()
    with NamedTemporaryFile(dir=directory.parent, prefix=".rtn-", suffix=".tmp") as tmp:
        path = Path(tmp.name) if created else dest
        # A frame touches virtually every page of a time-contiguous stack.
        # Assemble it in RAM so the filesystem sees just one sequential write.
        if created:
            stack = np.empty((SIDE, SIDE, len(files)), dtype=DTYPE)
        for start in range(0, len(files), BATCH):
            block = np.stack([_read(p) for p in files[start:start + BATCH]])
            pixels.update(block)
            if created:
                stack[:, :, start:start + len(block)] = block.transpose(1, 2, 0)
        if created:
            np.save(tmp.file, stack, allow_pickle=False)
            del stack
            tmp.flush()
            os.fsync(tmp.fileno())
        decoded = perf_counter()
        _verify(path, len(files), pixels)
        checksum = _digest(path)
        if created:
            os.link(path, dest)
    return dict(frames=len(files), created=created, sha256=checksum, bytes=dest.stat().st_size,
                pixels_sha256=pixels.hexdigest(), input_s=decoded - started,
                verify_s=perf_counter() - decoded)


def _convert(camera, directory, candidates):
    """Return no paths in exception text, even when a third-party reader fails."""
    try:
        files = tuple(p for p in candidates if _individual(p))
        if len(files) < 2:
            return None
        result = write_stack(directory, files)
        return dict(camera=camera, worker_id=worker_id, directory=str(directory), order=[p.name for p in files], **result)
    except Exception as exc:
        return dict(camera=camera, worker_id=worker_id, directory=str(directory), error=type(exc).__name__)


def _quiet_worker():
    global worker_id
    worker_id = uuid7()
    configure_native_environment()
    warnings.filterwarnings("ignore", module=r"astropy\.io\.fits")


def run(roots, workers, out, record):
    tasks = [(camera, d, files) for camera, root in roots for d, files in _folders(root)]
    tasks.sort(key=lambda t: -len(t[2]))
    if len({d.resolve() for _, d, _ in tasks}) != len(tasks):
        raise ValueError("Overlapping input trees")
    counts = {camera: dict(blocks=0, frames=0, created=0, bytes=0) for camera, _ in roots}
    failures = 0
    start = perf_counter()
    with (out / "stacks.jsonl").open("x") as log, ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=_quiet_worker) as pool:
        futures = [pool.submit(_convert, *task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue
            log.write(json.dumps({**public_ids(record), **result}) + "\n")
            log.flush()
            if "error" in result:
                failures += 1
                continue
            row = counts[result["camera"]]
            row["blocks"] += 1
            row["created"] += int(result["created"])
            row["frames"] += result["frames"]
            row["bytes"] += result["bytes"]
            if row["blocks"] % 25 == 0 or row["blocks"] <= 3:
                print(result["camera"], row["blocks"], row["frames"], round(perf_counter()-start, 2),
                      flush=True)
    total = sum(v["blocks"] for v in counts.values())
    frames = sum(v["frames"] for v in counts.values())
    record.update(blocks=total, pixels=total * SIDE**2, frames=frames, images_read=frames)
    summary = dict(**public_ids(record), commit=record["commit"], counts=counts, failures=failures,
                   shape=["row", "column", "frame"], dtype=DTYPE.str, origin=[0, 0],
                   order="lexical filename", numpy=np.__version__, astropy=astropy.__version__)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if failures or not total:
        record["end_reason"] = "sequence-errors" if failures else "empty-input"
        raise RuntimeError("Conversion incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for camera in ("c4", "c5"):
        parser.add_argument("--" + camera, type=Path, action="append", default=[],
                            help="First-quadrant tree or individual sequence, repeatable")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    roots = [(cam, root.absolute()) for cam in ("c4", "c5") for root in getattr(args, cam)]
    if not roots:
        parser.error("Provide at least one camera root")
    os.umask(0o077)
    config = Config.load()
    config.require_allocation(scheduled=True)
    with track("convert", "Include folder discovery, FITS decoding, stack writes and full pixel readback.",
               config=config, method="first-block", workers=args.workers, threads_per_worker=1,
               workload="First 256 by 256 pixels per individual frame in each sequence") as record:
        if record.get("source_dirty", True) or record.get("commit") != os.getenv("RTN_SUBMITTED_COMMIT"):
            record["end_reason"] = "source-drift"
            raise RuntimeError("Source drift")
        if not 1 <= args.workers <= min(6, max(1, allocation() - 1)):
            record["end_reason"] = "worker-limit"
            raise ValueError("Workers exceed CPU budget")
        out = config.path("RESULTS_ROOT") / record["experiment_id"] / record["run_id"]
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        link(config, record["run_id"], "results", out)
        run(roots, args.workers, out, record)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Stack conversion failed ({type(exc).__name__}). Check the private run receipt.")
