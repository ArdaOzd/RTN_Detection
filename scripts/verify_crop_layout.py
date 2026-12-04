"""Mirror companion files, audit both camera trees and publish the image list."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


CAMERAS = {"c4": "c4_img_1q", "c5": "c5_img_1q"}
COPY_BUFFER = 1024 * 1024


@dataclass
class Tree:
    files: set
    directories: set
    unusual: set
    size: int = 0


def scan_tree(root, *, measure_bytes=False):
    if not root.is_absolute() or root.resolve() != root or not root.is_dir():
        raise ValueError(f"Expected an absolute path to a real directory: {root}")
    pending = [root]
    tree = Tree(set(), set(), set())
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                relative = path.relative_to(root).as_posix()
                if entry.is_symlink():
                    tree.unusual.add(relative)
                elif entry.is_dir(follow_symlinks=False):
                    tree.directories.add(relative)
                    pending.append(path)
                elif entry.is_file(follow_symlinks=False):
                    tree.files.add(relative)
                    if measure_bytes:
                        tree.size += entry.stat(follow_symlinks=False).st_size
                else:
                    tree.unusual.add(relative)
    return tree


def is_camera_image(name):
    return PurePosixPath(name).suffix.lower() in (".fit", ".fits")


def output_name(name, *, directory=False):
    relative = PurePosixPath(name)
    parents = relative.parts if directory else relative.parts[:-1]
    suffixes = [part + "_1q" for part in parents]
    if not directory:
        suffixes.append(relative.name)
    return "/".join(suffixes)


def expected_paths(manifest_dir, camera, selected):
    paths = set()
    with (manifest_dir / f"{camera}.jsonl").open(encoding="utf-8") as listing:
        for index, line in enumerate(listing):
            if selected is not None and index not in selected:
                continue
            name = json.loads(line)
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name:
                raise ValueError(f"Invalid manifest path for {camera}: {name!r}")
            if not is_camera_image(name) or name in paths:
                raise ValueError(f"Invalid or duplicate manifest image for {camera}: {name!r}")
            paths.add(name)
    return paths


@contextmanager
def open_regular(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Expected a regular file: {path}")
        yield stream


def equal_contents(source, destination):
    with open_regular(source) as first, open_regular(destination) as second:
        if os.fstat(first.fileno()).st_size != os.fstat(second.fileno()).st_size:
            return False
        while chunk := first.read(COPY_BUFFER):
            if chunk != second.read(len(chunk)):
                return False
        return not second.read(1)


def copy_missing(source, destination, temporary_dir):
    if destination.exists() or destination.is_symlink():
        return False
    if destination.parent.resolve() != destination.parent:
        raise ValueError(f"Unsafe output parent directory: {destination.parent}")
    fd, filename = tempfile.mkstemp(prefix=".rtn-companion-", suffix=".tmp", dir=temporary_dir)
    staged = Path(filename)
    try:
        with os.fdopen(fd, "wb") as writer, open_regular(source) as reader:
            before = os.fstat(reader.fileno())
            shutil.copyfileobj(reader, writer, COPY_BUFFER)
            after = os.fstat(reader.fileno())
            if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
                raise ValueError(f"Source companion file changed during copy: {source}")
            writer.flush()
            os.fsync(writer.fileno())
        try:
            os.link(staged, destination)
        except FileExistsError:
            return False
        return True
    finally:
        staged.unlink()


def mirror_ancillary(source, destination, directories, sidecars):
    if destination.resolve() != destination:
        raise ValueError(f"Unsafe output camera directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    for relative in sorted(directories):
        directory = destination / relative
        if directory.resolve() != directory:
            raise ValueError(f"Unsafe output directory: {directory}")
        directory.mkdir(exist_ok=True)
    # Keep temporary copies outside the two audited camera directory trees.
    return sum(copy_missing(source / before, destination / after, destination.parent)
               for before, after in sidecars.items())


def inspect_camera(camera, manifest, args, output):
    camera_data = manifest["cameras"][camera]
    pilot = args.phase == "pilot"
    selected = set(camera_data["pilot_indices"]) if pilot else None
    images = expected_paths(args.run_dir, camera, selected)
    expected_count = manifest["pilot_size"] if pilot else camera_data["files"]
    if len(images) != expected_count:
        raise ValueError(f"Manifest lists {len(images)} {camera} images, expected {expected_count}")

    expected_images = {output_name(name) for name in images}
    target = output / CAMERAS[camera]
    expected_dirs = set()
    sidecars = {}
    copied = 0
    if not pilot:
        source = Path(manifest["config"][camera])
        source_tree = scan_tree(source)
        if source_tree.unusual:
            examples = sorted(source_tree.unusual)[:5]
            raise ValueError(f"{camera} has symlinks or special files in the source: {examples}")
        source_images = {name for name in source_tree.files if is_camera_image(name)}
        if source_images != images:
            missing = sorted(images - source_images)[:5]
            extra = sorted(source_images - images)[:5]
            raise ValueError(f"{camera} source images differ from the manifest, missing {missing}, extra {extra}")
        expected_dirs = {output_name(name, directory=True) for name in source_tree.directories}
        sidecars = {name: output_name(name) for name in source_tree.files - images}
        conflicts = expected_dirs & expected_images.union(sidecars.values())
        if conflicts:
            raise ValueError(f"{camera} filenames conflict with renamed directories: {sorted(conflicts)[:5]}")
        if args.mirror_ancillary:
            copied = mirror_ancillary(source, target, expected_dirs, sidecars)

    observed = scan_tree(target, measure_bytes=True)
    expected_files = expected_images.union(sidecars.values())
    files = {name for name in observed.files if is_camera_image(name)} if pilot else observed.files
    missing, extra = expected_files - files, files - expected_files
    missing_dirs = expected_dirs - observed.directories
    extra_dirs = set() if pilot else observed.directories - expected_dirs
    mismatches = set()
    if sidecars:
        mismatches = {after for before, after in sidecars.items()
                      if after in observed.files and not equal_contents(source / before, target / after)}

    record = {
        "audit_phase": args.phase,
        "camera": camera,
        "expected_files": len(expected_files),
        "observed_files": len(files),
        "expected_images": expected_count,
        "observed_bytes": observed.size,
        "expected_companions": len(sidecars),
        "copied_companions": copied,
        "expected_directories": len(expected_dirs) + 1 if not pilot else None,
        "observed_directories": len(observed.directories) + 1,
        "missing_files": len(missing),
        "extra_files": len(extra),
        "missing_directories": len(missing_dirs),
        "extra_directories": len(extra_dirs),
        "companion_mismatches": len(mismatches),
        "unexpected_entries": len(observed.unusual),
        "examples_missing": sorted(missing)[:5],
        "examples_extra": sorted(extra)[:5],
        "examples_missing_directories": sorted(missing_dirs)[:5],
        "examples_extra_directories": sorted(extra_dirs)[:5],
        "examples_companion_mismatches": sorted(mismatches)[:5],
        "examples_unexpected": sorted(observed.unusual)[:5],
    }
    failures = len(missing) + len(extra) + len(missing_dirs) + len(extra_dirs) + len(mismatches) + len(observed.unusual)
    return record, failures, {f"{CAMERAS[camera]}/{name}" for name in expected_images}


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
    parser.add_argument("--mirror-ancillary", action="store_true", help="Copy missing companion files and directories")
    parser.add_argument("--publish-list", action="store_true", help="Write processed_images.txt after a full audit")
    args = parser.parse_args()
    if args.phase == "pilot" and (args.mirror_ancillary or args.publish_list):
        parser.error("--mirror-ancillary and --publish-list require --phase full")
    with (args.run_dir / "manifest.json").open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    output = Path(manifest["config"]["output"])
    if not output.is_absolute() or output.resolve() != output:
        parser.error(f"Expected a real, absolute output root: {output}")
    if args.phase == "full":
        for camera in CAMERAS:
            source = Path(manifest["config"][camera]).resolve()
            if output.is_relative_to(source) or source.is_relative_to(output):
                parser.error(f"Source and output roots must not overlap: {source} and {output}")

    failures = 0
    observed_files = 0
    observed_bytes = 0
    paths = []
    for camera in CAMERAS:
        try:
            record, camera_failures, image_paths = inspect_camera(camera, manifest, args, output)
        except (OSError, ValueError) as error:
            print(f"{camera} {args.phase} audit: {error}", file=sys.stderr, flush=True)
            failures += 1
            continue
        failures += camera_failures
        observed_files += record["observed_files"]
        observed_bytes += record["observed_bytes"]
        if args.publish_list:
            paths.extend(image_paths)
        print(json.dumps(record), flush=True)
    if failures:
        return 1
    print(json.dumps({"audit_phase": args.phase, "observed_files": observed_files, "observed_bytes": observed_bytes}))
    if args.publish_list:
        publish_report(output, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
