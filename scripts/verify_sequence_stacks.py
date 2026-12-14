"""Reopen a published first-block collection through the modular image reader."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from rtn.runtime import configure_native_environment

if __name__ == "__main__":
    configure_native_environment()

import numpy as np

from codes.modular.cluster import Config
from codes.modular.compare_data import digest
from codes.modular.images import ImageReader
from rtn.processing import public_ids
from rtn.tracking import link, track


def verify_collection(run):
    """Check every output and both recorded digests without rereading FITS data."""
    summary = json.loads((run / "summary.json").read_text())
    if summary["failures"] or summary["origin"] != [0, 0]:
        raise ValueError("An intact first-block conversion receipt is required")
    counts = {camera: dict(blocks=0, frames=0, created=0, bytes=0) for camera in summary["counts"]}
    seen = set()
    reader = ImageReader()
    with (run / "stacks.jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            if public_ids(row) != public_ids(summary):
                raise ValueError("Run identity changed")
            directory = Path(row["directory"])
            path = directory.with_name(directory.name + "1b.npy")
            if path in seen or path.is_symlink() or not path.is_file():
                raise ValueError("Missing or repeated output")
            seen.add(path)
            names = row["order"]
            if len(names) != row["frames"] or names != sorted(set(names)):
                raise ValueError("Invalid source order")
            if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
                raise ValueError("The published NPY file changed")
            frames = reader.read_npy(path).images
            if frames.shape != (len(names), 256, 256) or frames.flags.writeable:
                raise ValueError("Incorrect mapped dimensions or mode")
            pixels = sha256()
            for start in range(0, len(frames), 64):
                pixels.update(np.ascontiguousarray(frames[start:start + 64]))
            if pixels.hexdigest() != row["pixels_sha256"]:
                raise ValueError("Mapped traces differ from the ordered source pixels")
            stats = counts[row["camera"]]
            stats["blocks"] += 1
            for key in ("frames", "bytes", "created"):
                stats[key] += int(row[key])
    if not seen or counts != summary["counts"]:
        raise ValueError("The collection differs from its summary")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Private conversion directory with stacks.jsonl and summary.json")
    args = parser.parse_args()
    config = Config.load()
    config.require_allocation(scheduled=True)
    with track("verify-stacks", "Hash stored bytes and compare mapped frames with decoded pixel digests.",
               config=config, method="first-block", workers=1, threads_per_worker=1,
               workload="Serial NPY readback with no FITS decoding", images_read=0) as record:
        if record.get("source_dirty", True) or record.get("commit") != os.getenv("RTN_SUBMITTED_COMMIT"):
            record["end_reason"] = "source-drift"
            raise RuntimeError("Source drift")
        out = config.path("RESULTS_ROOT") / record["experiment_id"] / record["run_id"]
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        link(config, record["run_id"], "results", out)
        link(config, record["run_id"], "conversion", args.run.resolve())
        counts = verify_collection(args.run)
        blocks = sum(row["blocks"] for row in counts.values())
        record.update(frames=sum(row["frames"] for row in counts.values()), blocks=blocks, pixels=blocks * 256**2)
        receipt = dict(**public_ids(record), commit=record["commit"], counts=counts,
                       conversion_run=json.loads((args.run / "summary.json").read_text())["run_id"])
        (out / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Stack verification failed ({type(exc).__name__}). Check the private run receipt.")
