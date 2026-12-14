"""Portable, path-free processing records. One current row per UUID, across sites."""

from collections import defaultdict
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
from tempfile import NamedTemporaryFile
import time
from uuid import UUID


LEDGER = Path(__file__).resolve().parents[1] / "results" / "processing.jsonl"
SITES = {"pbs": "fel", "slurm": "phoebe"}
FINAL = {"completed", "failed", "timeout", "cancelled"}
COUNTS = set("frames images_read blocks pixels candidates cpus workers threads_per_worker processes "
             "peak_threads gpus gpus_used gpu_sample_ms ram_sample_ms exit_code".split())
MEASURES = set("reserved_s elapsed_s queue_s cpu_s avg_cpus cpu_pct ram_mib peak_ram_mib gpu_avg_pct "
               "gpu_peak_pct vram_mib peak_vram_mib input_s prepare_s fit_s refine_s".split())
LABELS = {"key", "stage", "method", "end_reason", "ram_metric", "cohort"}
IDS = {"experiment_id", "run_id", "job_id", "replay_of"}
REQUIRED = {"experiment_id", "kind", "site", "stage", "status", "end_reason", "note"}
FIELDS = REQUIRED | COUNTS | MEASURES | LABELS | IDS | {
    "date", "started_utc", "finished_utc", "scheduler", "camera", "workload",
    "evidence", "gpu_model", "commit", "source_dirty", "submitted_commit", "component_commit",
}


def uuid7():
    """RFC 9562 UUIDv7 on Python versions predating uuid.uuid7."""
    bits = (time.time_ns() // 1_000_000) << 80
    bits |= 7 << 76 | secrets.randbits(12) << 64 | 2 << 62 | secrets.randbits(62)
    return str(UUID(int=bits))


def valid_id(value):
    if not isinstance(value, str) or not re.fullmatch(
            r"[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", value):
        raise ValueError("Expected a canonical UUIDv7")
    return value


def public_ids(record):
    return {key: valid_id(record[key]) for key in sorted(IDS) if key in record}


def revision():
    """Capture the checkout at execution, even when it differs from submission."""
    root = LEDGER.parents[1]

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True,
                              timeout=5).stdout.strip()

    try:
        commit = git("rev-parse", "--verify", "HEAD")
        if isinstance(commit, str) and re.fullmatch(r"[a-f0-9]{40,64}", commit):
            dirty = git("status", "--porcelain", "--", "codes", "rtn", "scripts")
            return {"commit": commit, "source_dirty": bool(dirty)}
    except (OSError, UnicodeError, subprocess.SubprocessError):
        pass
    return {}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def identity(row):
    return row.get("run_id", row["experiment_id"])


def validate_row(row):
    """Reject unexpected fields, non-finite numbers, paths and unstructured diagnostics."""
    if not isinstance(row, dict) or row.keys() - FIELDS or REQUIRED - row.keys():
        raise ValueError("Missing or unexpected processing fields")
    kind = row["kind"]
    if (kind not in {"experiment", "job", "run"} or (kind == "experiment") == ("run_id" in row)
            or (kind != "run" and ("job_id" in row or "replay_of" in row))
            or row["site"] not in {"fel", "phoebe", "local", "multiple"}
            or (row["site"] == "multiple" and kind != "experiment")
            or ("scheduler" in row and SITES.get(row["scheduler"]) != row["site"])
            or row["status"] not in FINAL | {"unknown", "running", "queued"}
            or row.get("camera", "c4") not in {"c4", "c5"}):
        raise ValueError("Invalid processing record type, site, camera or status")
    for key in IDS & row.keys():
        valid_id(row[key])
    for key in LABELS & row.keys():
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,119}", row[key]):
            raise ValueError("Invalid processing label")
    for key in {"note", "workload", "gpu_model"} & row.keys():
        value = row[key]
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ,.+()_%×'-]{0,239}", value)
                or re.search(r"\w\.[A-Za-z]|\d+\.\d+\.\d+\.\d+|[A-Za-z0-9_]{40}", value)):
            raise ValueError("Use a short public description without paths or identifiers")
    for key in (COUNTS | MEASURES) & row.keys():
        value = row[key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or (key in COUNTS and type(value) is not int)
                or (key != "exit_code" and value < 0)
                or (key in {"gpu_avg_pct", "gpu_peak_pct"} and value > 100)):
            raise ValueError("Invalid processing measurement")
    if "date" in row:
        date.fromisoformat(row["date"])
    for key in {"started_utc", "finished_utc"} & row.keys():
        if datetime.fromisoformat(row[key].replace("Z", "+00:00")).tzinfo != timezone.utc:
            raise ValueError("Expected a UTC timestamp")
    for key in {"submitted_commit", "commit", "component_commit"} & row.keys():
        if not re.fullmatch(r"[a-f0-9]{7,64}", row[key]):
            raise ValueError("Invalid source revision")
    if "source_dirty" in row and (type(row["source_dirty"]) is not bool or "commit" not in row):
        raise ValueError("Invalid source revision status")
    if "evidence" in row and not re.fullmatch(
            r"(?:results|docs|codes)/[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*\.[a-z0-9]+", row["evidence"]):
        raise ValueError("Use a public repository evidence path")


def validate(rows):
    index = {}
    keys = set()
    for pos, row in enumerate(rows, 1):
        try:
            validate_row(row)
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"Invalid processing record at line {pos}") from None
        uid = identity(row)
        if uid in index or row.get("key") in keys:
            raise ValueError(f"Duplicate processing identity at line {pos}")
        if "key" in row:
            keys.add(row["key"])
        index[uid] = row
    for row in rows:
        exp = index.get(row["experiment_id"], {})
        if exp.get("kind") != "experiment" or exp["site"] not in ("multiple", row["site"]):
            raise ValueError("Missing or incompatible experiment")
        if "job_id" in row:
            job = index.get(row["job_id"], {})
            if (job.get("kind") != "job" or job["experiment_id"] != row["experiment_id"]
                    or job["site"] != row["site"]):
                raise ValueError("Missing or incompatible job")
        if "replay_of" in row and (row["replay_of"] == identity(row)
                                  or index.get(row["replay_of"], {}).get("kind") != "run"):
            raise ValueError("Missing or invalid original run")


def _object(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate processing field")
    return row


def parse(text):
    rows = []
    for pos, line in enumerate(text.splitlines(), 1):
        try:
            rows.append(json.loads(line, object_pairs_hook=_object))
        except ValueError:
            raise ValueError(f"Malformed processing JSON at line {pos}") from None
    return rows


def read(path=LEDGER):
    return parse(Path(path).read_text(encoding="utf-8"))


def recent(limit=10, path=LEDGER):
    """Seek from the end. Parse only the requested 5–10 most recent lines."""
    if not 5 <= limit <= 10:
        raise ValueError("Read five to ten lines for estimates")
    with Path(path).open("rb") as stream:
        position = stream.seek(0, os.SEEK_END)
        tail = b""
        while position and tail.count(b"\n") <= limit:
            length = min(4096, position)
            position -= length
            stream.seek(position)
            tail = stream.read(length) + tail
    rows = parse(b"\n".join(tail.splitlines()[-limit:]).decode("utf-8"))
    for row in rows:
        validate_row(row)
    return rows


def write(path, rows):
    """Atomic replacement also protects readers during a simultaneous collection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                      + "\n" for row in rows)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        tmp.write(content)
    os.replace(tmp.name, path)


def merge(existing, additions):
    """Update a live row by ID, preserving terminal receipts on repeated imports."""
    validate(existing)
    index = {identity(r): r for r in existing}
    for row in additions:
        validate_row(row)
        key = identity(row)
        old = index.get(key)
        if old is not None:
            if any(row.get(k) != old.get(k) for k in ("kind", "experiment_id", "job_id", "key")):
                raise ValueError("Conflicting UUID assignment")
            if row["kind"] == "experiment" and "key" not in row:
                continue  # Derived again after merging every server.
            if row["site"] != old["site"] or row["stage"] != old["stage"]:
                raise ValueError("Conflicting site or stage")
            if old["status"] in FINAL:
                if row["status"] not in FINAL:
                    continue
                # Preserve curator annotations when a server exports its original
                # machine-generated wording again. Measurements stay immutable.
                row = {**row, **{k: old[k] for k in ("note", "workload") if k in old}}
                if any(old[k] != row[k] for k in old.keys() & row.keys()):
                    raise ValueError("Conflicting terminal processing receipts")
            elif row["status"] == "queued" and old["status"] == "running":
                continue
            row = {**old, **row}
        index[key] = row
    grouped = defaultdict(list)
    for row in index.values():
        if row["kind"] != "experiment":
            grouped[row["experiment_id"]].append(row)
    for uid, members in grouped.items():
        if uid in index and ("key" in index[uid] or index[uid]["kind"] != "experiment"):
            continue
        sites = {r["site"] for r in members}
        statuses = {r["status"] for r in members}
        status = next(s for s in ("running", "queued", "unknown", "timeout", "failed", "cancelled",
                                  "completed") if s in statuses)
        row = dict(index.get(uid, {}))
        row.setdefault("note", "Check individual attempts and count each reservation once.")
        dates = [r["date"] for r in members if "date" in r]
        if dates:
            row["date"] = min(dates)
        row.update(kind="experiment", experiment_id=uid, site=next(iter(sites)) if len(sites) == 1
                   else "multiple", stage="experiment", status=status, end_reason="member-status")
        index[uid] = row
    # Keep historical same-day evidence in import order and live attempts in
    # execution order, even when an older experiment is resumed on another site.
    def order(row):
        if "key" in row:
            return (0, row.get("date", ""))
        stamp = row.get("finished_utc") or row.get("started_utc")
        if stamp:
            return (1, datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp())
        return (1, (UUID(identity(row)).int >> 80) / 1000)

    rows = sorted(index.values(), key=order)
    validate(rows)
    return rows


def backfill(existing, history):
    """Mint legacy identifiers once. Re-importing never overwrites richer local evidence."""
    records = list(history)
    ids = {row["key"]: identity(row) for row in existing if "key" in row}
    unseen = {}
    for item in records:
        if item["key"] not in ids:
            if item["key"] in unseen:
                raise ValueError("Duplicate historical key")
            unseen[item["key"]] = uuid7()
    ids.update(unseen)
    additions = []
    for item in records:
        if item["key"] not in unseen:
            continue
        row = dict(item)
        row["experiment_id"] = ids[row.pop("experiment")]
        if row["kind"] != "experiment":
            row["run_id"] = ids[row["key"]]
        if "job" in row:
            row["job_id"] = ids[row.pop("job")]
        if "replay" in row:
            row["replay_of"] = ids[row.pop("replay")]
        additions.append(row)
    return merge(existing, additions)
