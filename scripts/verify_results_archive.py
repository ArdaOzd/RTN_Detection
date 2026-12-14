"""Verify the frozen RTN result archives without disclosing acquisition paths."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


RESULTS = Path(__file__).resolve().parents[1] / "results"


def paper_records(item):
    if isinstance(item, list):
        for value in item:
            yield from paper_records(value)
    elif isinstance(item, dict):
        if {"path", "bytes", "sha256"} <= item.keys():
            yield item["path"], item
        else:
            for value in item.values():
                yield from paper_records(value)


def inventory(root, compact):
    index = json.loads((root / "archive-index.json").read_text())
    if not index:
        raise ValueError("Empty archive index")
    yield "Git evidence", root, index
    if compact:
        return
    folder = root / "singular"
    paper = json.loads((folder / "result-manifest.json").read_text())
    entries = dict(paper_records(paper))
    if (len(entries) != paper["recorded_file_count"] or
            sum(d["bytes"] for d in entries.values()) != paper["recorded_file_bytes"]):
        raise ValueError("Incomplete paper manifest")
    yield "Paper comparison", folder, entries
    study = folder / "solver-study-20261212"
    yield "Solver comparison", study, json.loads((study / "manifest.json").read_text())["artifacts"]


def verify(root, *, compact=False):
    root = root.resolve()
    policy = root.parent / "codes/singular/refinement_policy_v2.json"
    ok = True
    for label, base, entries in inventory(root, compact):
        verified = missing = changed = 0
        for relative, expected in entries.items():
            path = (base / relative).resolve()
            if not path.is_relative_to(root) and path != policy:
                raise ValueError("Unexpected archive target")
            if not path.is_file():
                missing += 1
                continue
            with path.open("rb") as stream:
                matches = (path.stat().st_size == expected["bytes"] and
                           hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"])
            if matches:
                verified += 1
            else:
                changed += 1
        print(f"{label} — {verified} verified, {missing} missing, {changed} changed")
        ok &= bool(entries) and missing == changed == 0
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="Check only evidence shipped with Git")
    try:
        sys.exit(0 if verify(RESULTS, compact=parser.parse_args().compact) else 1)
    except (OSError, KeyError, ValueError, TypeError):
        sys.exit("Archive inventory unreadable or invalid")
