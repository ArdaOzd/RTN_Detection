#!/usr/bin/env python3
"""Check staged Git blobs for local config, FITS data, and generated artifacts."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import Counter


# Keep compact evidence and manifests in Git; cap files in results/ and output/
# at 10 MiB per blob, measured before Git compression.
MAX_RESULT_BYTES = 10 * 1024 * 1024
RESULT_DIRECTORIES = {"results", "output", "outputs"}
FITS_SUFFIX = re.compile(r"\.(?:fits?|fts)(?:\.|$)|\.fz$")
FITS_MAGIC = (b"SIMPLE  =", b"XTENSION=")
FITS_MAGIC_BYTES = len(FITS_MAGIC[0])
ARCHIVE_SUFFIXES = (
    ".npy", ".npz", ".h5", ".hdf5", ".zarr", ".parquet", ".pkl", ".pickle",
    ".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".zst", ".bin", ".dat",
    ".pt", ".pth", ".safetensors",
)
TEMPLATE_SUFFIXES = (".example", ".sample", ".template")


def git(*args: str, data: bytes = b"") -> bytes:
    return subprocess.run(
        ["git", *args], input=data, capture_output=True, check=True
    ).stdout


def staged_entries():
    raw_diff = git(
        "diff", "--cached", "--raw", "--no-abbrev", "-z", "--no-renames",
        "--no-ext-diff", "--no-relative", "--ita-invisible-in-index",
        "--diff-filter=AMT", "--",
    )
    entries = raw_diff.split(b"\0")[:-1]
    for index in range(0, len(entries), 2):
        _, mode, _, object_id, _ = entries[index].split()
        path = os.fsdecode(entries[index + 1]).casefold().split("/")
        yield mode, object_id, path


def is_local_config(name: str) -> bool:
    return name in {".config", ".env"} or name.startswith((".config.", ".env."))


def path_violation(path: list[str]) -> str | None:
    directories, name = path[:-1], path[-1]
    if any(is_local_config(part) for part in directories) or (
        is_local_config(name) and not name.endswith(TEMPLATE_SUFFIXES)
    ):
        return "local configuration or environment file"
    if FITS_SUFFIX.search(name):
        return "FITS filename"
    if name.endswith(ARCHIVE_SUFFIXES) or ".tar." in name or any(
        directory.endswith(".zarr") for directory in directories
    ):
        return "generated binary or archive filename"
    return None


def blob_sizes(object_ids: list[bytes]) -> dict[bytes, int]:
    if not object_ids:
        return {}
    lines = git(
        "cat-file", "--batch-check=%(objectname) %(objectsize)",
        data=b"\n".join(object_ids) + b"\n",
    ).splitlines()
    sizes = {object_id: int(size) for object_id, size in map(bytes.split, lines)}
    if set(sizes) != set(object_ids):
        raise ValueError("Missing staged blob sizes")
    return sizes


def has_fits_magic(object_id: bytes) -> bool:
    with subprocess.Popen(
        ["git", "cat-file", "blob", os.fsdecode(object_id)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        prefix = process.stdout.read(FITS_MAGIC_BYTES)
    if len(prefix) != FITS_MAGIC_BYTES:
        raise ValueError("Could not read the staged blob prefix")
    return prefix.startswith(FITS_MAGIC)


def staged_violations() -> Counter[str]:
    findings = Counter()
    candidates = []
    for mode, object_id, path in staged_entries():
        violation = path_violation(path)
        if violation:
            findings[violation] += 1
        elif mode.startswith(b"100"):
            candidates.append((object_id, path))

    sizes = blob_sizes(list(dict.fromkeys(object_id for object_id, _ in candidates)))
    for object_id, path in candidates:
        size = sizes[object_id]
        if size > MAX_RESULT_BYTES and RESULT_DIRECTORIES.intersection(path[:-1]):
            findings["result or output blob over 10 MiB"] += 1
        elif size >= FITS_MAGIC_BYTES and has_fits_magic(object_id):
            findings["FITS header in staged blob"] += 1
    return findings


def main() -> int:
    try:
        findings = staged_violations()
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError):
        print("Could not check the staged Git blobs.", file=sys.stderr)
        return 2
    if findings:
        print("Staged artifact check failed.", file=sys.stderr)
        for finding, count in sorted(findings.items()):
            print(f"  {finding} ({count})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
