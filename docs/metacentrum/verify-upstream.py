#!/usr/bin/env python3
"""Verify the vendored Git blobs and the official English Markdown export."""

import argparse
import hashlib
from pathlib import Path
import re
import stat
import sys


SITE_MANIFEST_PREFIX = "https://docs.metacentrum.cz/en/llms.mdx/docs/"


def verify_source(root, errors):
    manifest = root / "git-blobs.tsv"
    expected_paths = set()
    recorded_dangling = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        mode, digest, name = line.split("\t")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative in expected_paths:
            errors.append(f"Invalid or repeated source path: {name}")
            continue
        expected_paths.add(relative)
        path = root / relative
        if path.is_symlink():
            actual_mode = "120000"
            data = path.readlink().as_posix().encode("utf-8")
            target = path.resolve()
            if not target.is_relative_to(root):
                errors.append(f"Source symlink points outside the mirror: {name}")
            elif not target.exists():
                recorded_dangling.append(name)
        elif path.is_file():
            is_executable = path.stat().st_mode & stat.S_IXUSR
            actual_mode = "100755" if is_executable else "100644"
            data = path.read_bytes()
        else:
            errors.append(f"Source path is missing: {name}")
            continue
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
        if (mode, digest) != (actual_mode, blob.hexdigest()):
            errors.append(f"Source path differs from its upstream Git blob: {name}")

    metadata_paths = {Path("SOURCE.md"), Path("git-blobs.tsv")}
    actual_paths = {
        path.relative_to(root)
        for path in root.rglob("*")
        if (path.is_symlink() or path.is_file()) and path.relative_to(root).parts[0] != "rendered"
    }
    for extra in sorted(actual_paths - expected_paths - metadata_paths):
        errors.append(f"Source path is missing from the manifest: {extra}")
    return len(expected_paths), len(recorded_dangling)


def verify_rendered(root, errors):
    rendered = root / "rendered"
    filenames = {"llms.txt", "llms-full.txt"}
    checksums = {}
    for line in (rendered / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        checksums[name] = digest
    if set(checksums) != filenames:
        errors.append("Rendered checksums must cover llms.txt and llms-full.txt")
    for name in sorted(filenames & checksums.keys()):
        if hashlib.sha256((rendered / name).read_bytes()).hexdigest() != checksums[name]:
            errors.append(f"Rendered export checksum differs: {name}")

    links = (rendered / "llms.txt").read_text(encoding="utf-8").splitlines()
    listed_routes = set()
    for link in links:
        if not (link.startswith(SITE_MANIFEST_PREFIX) and link.endswith("/content.md")):
            errors.append(f"Unexpected export route: {link}")
            continue
        slug = link.removeprefix(SITE_MANIFEST_PREFIX).removesuffix("/content.md")
        listed_routes.add(f"/en/docs/{slug}")
    text = (rendered / "llms-full.txt").read_text(encoding="utf-8")
    headings = re.findall(r"^# .+ \((/en/docs/[^)]+)\)$", text, re.MULTILINE)
    if not listed_routes or len(links) != len(listed_routes) or len(headings) != len(set(headings)):
        errors.append("Rendered route list or document headings are empty or contain duplicates")
    if listed_routes != set(headings):
        errors.append("Rendered document headings differ from the official route list")
    return len(listed_routes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).with_name("upstream"))
    root = parser.parse_args().root.resolve()
    errors = []
    blobs, dangling = verify_source(root, errors)
    routes = verify_rendered(root, errors)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Verified {blobs} upstream blobs ({dangling} dangling upstream symlinks) and {routes} rendered routes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
