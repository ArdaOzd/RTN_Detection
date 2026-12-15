"""Freeze complete private result inventories and publish only their digests and counts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from rtn.runtime import configure_native_environment

if __name__ == "__main__":
    configure_native_environment()

from codes.modular.cluster import Config, allocation
from rtn.processing import public_ids
from rtn.tracking import link, track
from scripts.analysis_integrity import compare, snapshot


def _write(path, data):
    with open(path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(output, items, pairs, ids):
    """Keep manifests private. Check raw file bytes, all array payloads and declared digests."""
    names = [name for name, *_ in [*items, *pairs]]
    if (not names or len(set(names)) != len(names)
            or not all(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name) for name in names)):
        raise ValueError("Supply unique short public labels")
    for _, *roots in [*items, *pairs]:
        if any(output.resolve().is_relative_to(Path(p).resolve()) for p in roots):
            raise ValueError("Use a new directory outside the measured trees")
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    summary = dict(**ids, inventories={}, comparisons={}, passed=True)
    for name, path in items:
        inventory = snapshot(path)
        sha = _write(output / (name + ".json"), dict(**ids, **inventory))
        summary["inventories"][name] = {
            "manifest_sha256": sha, "files": inventory["file_count"],
            "arrays": inventory["array_count"], "issues": len(inventory["issues"]),
            "bytes": sum(item["size"] for item in inventory["files"].values()),
        }
        summary["passed"] &= bool(inventory["file_count"]) and not inventory["issues"]
    for name, before, after in pairs:
        report = compare(before, after)
        sha = _write(output / (name + ".json"), dict(**ids, **report))
        archives = {key: rec["sha256"] for key, rec in report["before"]["files"].items()
                    if "arrays" in rec}
        exact = sum(report["after"]["files"].get(key, {}).get("sha256") == digest
                    for key, digest in archives.items())
        summary["comparisons"][name] = {
            "manifest_sha256": sha, "archives": len(archives), "exact_archives": exact,
            "arrays": len(report["arrays"]),
            **{key: report[key] for key in ("scientific_equal", "bitwise_equal", "input_equal",
                                           "settings_equal", "input_metadata_equal")},
        }
        summary["passed"] &= (report["scientific_equal"] and report["bitwise_equal"]
                              and exact == len(archives) > 0)
    _write(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include", nargs=2, action="append", default=[], metavar=("LABEL", "PATH"))
    parser.add_argument("--pair", nargs=3, action="append", default=[], metavar=("LABEL", "BEFORE", "AFTER"))
    args = parser.parse_args()
    cfg = Config.load()
    cfg.require_allocation(scheduled=True)
    dest = cfg.location("RESULTS_ROOT", args.output)
    if not dest.resolve().is_relative_to(cfg.path("RESULTS_ROOT").resolve()):
        raise ValueError("Keep the inventories inside the private results area")
    with track("verify", "Stream SHA-256 over all files and array payloads.",
               cpus=allocation(), workers=0, threads_per_worker=1,
               workload="Artifact inventory and numerical comparisons") as row:
        if row.get("source_dirty", True) or row["commit"] != os.environ.get("RTN_SUBMITTED_COMMIT"):
            raise RuntimeError("Unverified source")
        result = seal(dest, args.include, args.pair, public_ids(row))
        link(cfg, row["run_id"], "manifests", dest)
        if not result["passed"]:
            row.update(end_reason="integrity-failed")
            raise RuntimeError("Artifact verification failed")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"Inventory failed ({type(error).__name__})")
