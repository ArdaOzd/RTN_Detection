"""Remove a task-generated unpacked tile once its verified gzip copy is durable."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from codes.modular.archive_paper_tile import digest, load_json


def retire(directory):
    record = load_json(directory / "raw-archive.json")
    source = directory / "raw.npy"
    archive = directory / "raw.npy.gz"
    expected = load_json(directory / "tile.json")
    archive_bytes = archive.stat().st_size
    if archive_bytes != record["archive_bytes"] or record["decoded_sha256"] != expected["raw_npy_sha256"] \
            or digest(archive) != record["archive_sha256"]:
        raise ValueError("Raw tile and archive receipts disagree")
    with gzip.open(archive, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["decoded_sha256"]:
            raise ValueError("The archived bytes could not reproduce the original tile")
    present = source.exists()
    if present:
        if source.is_symlink() or not source.is_file() or source.stat().st_size != record["decoded_bytes"] \
                or digest(source) != record["decoded_sha256"]:
            raise ValueError("The unpacked file is not the task-generated tile verified by this archive")
        source.unlink()
    return {"sensor": expected["sensor"], "retired_unpacked_copy": present, "archive_verified": True,
            "archive_bytes": archive_bytes, "decoded_sha256": record["decoded_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(retire(args.input)), flush=True)


if __name__ == "__main__":
    main()
