"""Archive or restore a paper-tile NumPy stack with byte-for-byte verification."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import perf_counter


CHUNK_BYTES = 1024**2


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def archive(directory):
    source = directory / "raw.npy"
    expected = load_json(directory / "tile.json")
    destination = directory / "raw.npy.gz"
    metadata = directory / "raw-archive.json"
    if metadata.is_file():
        record = load_json(metadata)
        if record["archive_sha256"] != digest(destination) or record["decoded_sha256"] != expected["raw_npy_sha256"]:
            raise ValueError("The existing archive does not match the recorded tile and archive digests")
        return record

    started = perf_counter()
    with TemporaryDirectory(dir=directory, prefix=".archive-") as stage:
        temporary = Path(stage) / destination.name
        with source.open("rb") as raw, temporary.open("wb") as compressed:
            with gzip.GzipFile(filename="", fileobj=compressed, mode="wb", compresslevel=3, mtime=0) as writer:
                copyfileobj(raw, writer, length=CHUNK_BYTES)
        compression_seconds = perf_counter() - started
        with gzip.open(temporary, "rb") as reader:
            decoded_sha256 = hashlib.file_digest(reader, "sha256").hexdigest()
        if decoded_sha256 != expected["raw_npy_sha256"]:
            raise ValueError("Decoded archive does not match the original tile digest")
        record = {
            "sensor": expected["sensor"],
            "shape_fyx": expected["shape_fyx"],
            "dtype": expected["dtype"],
            "archive": destination.name,
            "archive_bytes": temporary.stat().st_size,
            "archive_sha256": digest(temporary),
            "decoded": source.name,
            "decoded_bytes": source.stat().st_size,
            "decoded_sha256": decoded_sha256,
            "compression_level": 3,
            "compression_seconds": compression_seconds,
            "verified_wall_seconds": perf_counter() - started,
        }
        temporary_metadata = Path(stage) / metadata.name
        temporary_metadata.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(destination)
        temporary_metadata.replace(metadata)
    return record


def restore(directory, output):
    record = load_json(directory / "raw-archive.json")
    archive_path = directory / "raw.npy.gz"
    if record["archive_sha256"] != digest(archive_path):
        raise ValueError("Gzip archive failed its recorded digest")
    if output.exists():
        if record["decoded_sha256"] != digest(output):
            raise ValueError("An existing output has a different decoded digest")
        return record
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".restore-") as stage:
        temporary = Path(stage) / "raw.npy"
        with gzip.open(archive_path, "rb") as reader, temporary.open("wb") as writer:
            copyfileobj(reader, writer, length=CHUNK_BYTES)
        if record["decoded_sha256"] != digest(temporary):
            raise ValueError("Restored NumPy stack failed its recorded digest")
        temporary.replace(output)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("archive").add_argument("--input", type=Path, required=True)
    restore_parser = commands.add_parser("restore")
    restore_parser.add_argument("--input", type=Path, required=True)
    restore_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = archive(args.input) if args.action == "archive" else restore(args.input, args.output)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
