"""Audit the FITS tree and publish the verified relative path list."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path, PurePosixPath


def scan_output(root):
    if root.is_symlink():
        raise ValueError(f"Expected a real output directory: {root}")
    directories = [root]
    files = set()
    sizes = 0
    unusual = []
    while directories:
        directory = directories.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_symlink():
                    unusual.append(str(path.relative_to(root)))
                elif entry.is_dir(follow_symlinks=False):
                    directories.append(path)
                elif entry.is_file(follow_symlinks=False):
                    files.add(path.relative_to(root).as_posix())
                    sizes += entry.stat(follow_symlinks=False).st_size
                else:
                    unusual.append(str(path.relative_to(root)))
    return files, sizes, unusual


def expected_paths(manifest_dir, camera, selected):
    paths = set()
    with (manifest_dir / f"{camera}.jsonl").open(encoding="utf-8") as listing:
        for index, line in enumerate(listing):
            if selected is not None and index not in selected:
                continue
            relative = PurePosixPath(json.loads(line))
            result = "/".join([part + "_1q" for part in relative.parts[:-1]] + [relative.name])
            if result in paths:
                raise RuntimeError(f"Duplicate expected {camera} path: {result}")
            paths.add(result)
    return paths


def validate_report(path, sorted_paths):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular list file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for index, name in enumerate(sorted_paths, start=1):
            line = stream.readline()
            if line != name.encode("utf-8") + b"\n":
                raise ValueError(f"Path list differs at line {index}: {path}")
            digest.update(line)
        if stream.read(1):
            raise ValueError(f"Path list has unexpected entries: {path}")
    return digest.hexdigest()


def publish_report(output, paths):
    report = output / "processed_images.txt"
    sorted_paths = sorted(paths)
    if len(set(sorted_paths)) != len(sorted_paths):
        raise ValueError("Duplicate relative paths in verified output")
    if any("\n" in name or "\r" in name for name in sorted_paths):
        raise ValueError("A relative path contains a line separator")

    fd, filename = tempfile.mkstemp(prefix=".processed-images-", suffix=".tmp", dir=output)
    staging = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            for name in sorted_paths:
                stream.write(name + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        expected_digest = validate_report(staging, sorted_paths)
        try:
            os.link(staging, report)
        except FileExistsError:
            pass
        digest = validate_report(report, sorted_paths)
        if digest != expected_digest:
            raise ValueError("Published path list differs from the verified staging file")
    finally:
        staging.unlink()
    print(json.dumps({"path_list": str(report), "lines": len(sorted_paths), "sha256": digest}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory with the prepared crop manifests")
    parser.add_argument("--phase", choices=("pilot", "full"), default="full")
    parser.add_argument("--publish-list", action="store_true", help="Write processed_images.txt after a full audit")
    args = parser.parse_args()
    if args.publish_list and args.phase != "full":
        parser.error("--publish-list requires --phase full")
    with (args.run_dir / "manifest.json").open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    output = Path(manifest["config"]["output"])
    pilot = args.phase == "pilot"
    failures = 0
    observed_files = 0
    observed_bytes = 0
    paths = []
    for camera in ("c4", "c5"):
        camera_data = manifest["cameras"][camera]
        selected = set(camera_data["pilot_indices"]) if pilot else None
        expected = expected_paths(args.run_dir, camera, selected)
        expected_count = manifest["pilot_size"] if pilot else camera_data["files"]
        observed, sizes, unusual = scan_output(output / f"{camera}_img_1q")
        missing, extra = expected - observed, observed - expected
        failures += len(missing) + len(extra) + len(unusual) + (len(expected) != expected_count)
        observed_files += len(observed)
        observed_bytes += sizes
        if args.publish_list:
            paths.extend(f"{camera}_img_1q/{path}" for path in observed)
        print(json.dumps({
            "audit_phase": args.phase,
            "camera": camera,
            "expected_files": expected_count,
            "observed_files": len(observed),
            "observed_bytes": sizes,
            "missing_files": len(missing),
            "extra_files": len(extra),
            "unexpected_entries": len(unusual),
            "examples_missing": sorted(missing)[:5],
            "examples_extra": sorted(extra)[:5],
            "examples_unexpected": unusual[:5],
        }))
    if failures:
        return 1
    print(json.dumps({"audit_phase": args.phase, "observed_files": observed_files, "observed_bytes": observed_bytes}))
    if args.publish_list:
        publish_report(output, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
