"""Create, collect, validate and query the versioned RTN processing ledger."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import sys

from codes.modular.cluster import Config
from rtn.processing import LEDGER, backfill, merge, parse, read, recent, uuid7, validate, validate_row, write
from rtn.tracking import by_id, collect, link, locked, register, track
from scripts.check_project_memory import finding_types


def comparable(rows, site, stage, kind, **filters):
    """Keep process and job times, input sizes, hardware and methods separate."""
    columns = ("camera", "method", "cohort", "workload", "blocks", "pixels", "frames",
               "images_read", "candidates", "cpus", "gpus", "gpu_model")
    groups = defaultdict(list)
    for row in rows:
        if (row["site"], row["stage"], row["kind"]) != (site, stage, kind):
            continue
        if all(value is None or row.get(key) == value for key, value in filters.items()):
            groups[tuple(row.get(c) for c in columns)].append(row)
    for values, group in groups.items():
        good = [r["elapsed_s"] for r in group if r["status"] == "completed" and "elapsed_s" in r]
        timeouts = [r.get("elapsed_s", r.get("reserved_s")) for r in group if r["status"] == "timeout"]
        result = {k: v for k, v in zip(columns, values) if v is not None}
        result.update(statuses=dict(Counter(r["status"] for r in group)), n=len(good))
        result["commits"] = sorted({r.get("commit", "unknown") for r in group})
        if any(r.get("source_dirty") for r in group):
            result["includes_source_changes"] = True
        if good:
            result.update(min_s=min(good), median_s=statistics.median(good), max_s=max(good))
        if timeouts:
            result["timeout_lower_bounds_s"] = [t for t in timeouts if t is not None]
        yield result


def update(path, additions=None):
    """One writer per checkout, including concurrent imports from two servers."""
    with locked(path.parent):
        rows = read(path) if path.exists() else []
        if additions is None:
            from scripts.import_processing_history import history
            result = backfill(rows, history())
        else:
            result = merge(rows, additions)
        if rows != result:
            write(path, result)
        return result


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("id", help="Mint a fresh experiment UUIDv7")
    lookup = actions.add_parser("lookup", help="Find one UUID and its public evidence and private artifact roles")
    lookup.add_argument("uuid")
    attach = actions.add_parser("link", help="Link an additional local result, report or log to a UUID")
    attach.add_argument("uuid")
    attach.add_argument("role")
    attach.add_argument("target", type=Path)
    actions.add_parser("validate").add_argument("--staged", action="store_true")
    actions.add_parser("backfill", help="Import only missing reviewed historical keys")
    actions.add_parser("collect", help="Export public receipts on this server").add_argument("output", type=Path)
    actions.add_parser("merge", help="Merge public JSONL exports and receipts").add_argument(
        "inputs", type=Path, nargs="+")
    stats = actions.add_parser("stats", help="Summarize comparable elapsed times")
    stats.add_argument("site", choices=["fel", "phoebe", "local"])
    stats.add_argument("stage")
    stats.add_argument("--kind", choices=["job", "run"], default="job")
    stats.add_argument("--camera", choices=["c4", "c5"])
    stats.add_argument("--method")
    stats.add_argument("--cpus", type=int)
    stats.add_argument("--last", type=int, choices=range(5, 11), default=10)
    for action in ("register", "run"):
        cmd = actions.add_parser(action, help="Register a reservation or wrap an uninstrumented process")
        cmd.add_argument("--stage", required=True)
        cmd.add_argument("--note", required=True)
        cmd.add_argument("--method")
        cmd.add_argument("--camera", choices=["c4", "c5"])
        cmd.add_argument("--workload")
        for field in ("blocks", "pixels", "frames", "images-read", "candidates"):
            cmd.add_argument("--" + field, type=int)
        if action == "register":
            cmd.add_argument("number", help="Private scheduler number or individual array element")
        else:
            cmd.add_argument("--gpu", action="store_true")
            cmd.add_argument("command", nargs=argparse.REMAINDER)
    opts = parser.parse_args(args)
    if opts.action == "id":
        print(uuid7())
        return
    if opts.action in ("link", "lookup"):
        config = Config.load(opts.config)
        directory = by_id(config, opts.uuid)
        if opts.action == "link":
            if not opts.target.exists():
                parser.error("The artifact is unavailable")
            link(config, opts.uuid, opts.role, opts.target)
            return
        rows = read()
        parents = {r["job_id"] for r in rows if r.get("run_id") == opts.uuid and "job_id" in r}
        matches = [r for r in rows if opts.uuid in (r["experiment_id"], r.get("run_id"), r.get("job_id"),
                                                    r.get("replay_of")) or r.get("run_id") in parents]
        for row in matches:
            validate_row(row)
            print(json.dumps(row))
        if directory.is_dir():
            print("Local links", *sorted(p.name for p in directory.iterdir() if p.is_symlink()))
        elif not matches:
            parser.error("No matching ledger row or private artifact index on this site")
        return
    if opts.action == "validate":
        if opts.staged:
            rows = parse(subprocess.run(["git", "show", ":results/processing.jsonl"],
                                        capture_output=True, check=True, text=True).stdout)
        else:
            rows = read()
        validate(rows)
        if not rows or any(finding_types(json.dumps(row)) for row in rows):
            raise ValueError("Empty ledger or possible private data")
    elif opts.action == "stats":
        rows = recent(opts.last)
        results = list(comparable(rows, opts.site, opts.stage, opts.kind, camera=opts.camera,
                                  method=opts.method, cpus=opts.cpus))
        if not results:
            print("No matching records. Size a small scheduled pilot.")
        for result in results:
            print(json.dumps(result))
        return
    elif opts.action == "backfill":
        rows = update(LEDGER)
    elif opts.action == "merge":
        rows = update(LEDGER, [row for path in opts.inputs for row in read(path)])
    elif opts.action == "collect":
        if opts.output.resolve() == LEDGER.resolve() or opts.output.exists():
            parser.error("Choose a fresh export outside the ledger")
        rows = collect(Config.load(opts.config))
        for row in rows:
            validate_row(row)
        write(opts.output, rows)
    else:
        config = Config.load(opts.config)
        fields = {k: v for k, v in vars(opts).items() if v is not None and k not in
                  {"action", "config", "number", "gpu", "command"}}
        if opts.action == "register":
            row = register(config, opts.number, **fields)
        else:
            command = opts.command[1:] if opts.command[:1] == ["--"] else opts.command
            if not command:
                parser.error("Supply a command after --")
            config.require_allocation(cuda=opts.gpu, scheduled=True)
            with track(**fields, gpu=opts.gpu, config=config) as row:
                print(row["experiment_id"], row["run_id"], flush=True)
                result = subprocess.run(command)
                row["exit_code"] = result.returncode
                if result.returncode:
                    row["end_reason"] = "nonzero-exit"
                    raise SystemExit(result.returncode)
            return
        print(row["experiment_id"], row["run_id"])
        return
    print(len(rows), "records", dict(Counter(r["kind"] for r in rows)),
          dict(Counter(r["status"] for r in rows)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"Processing statistics failed ({type(error).__name__}). Check fields, IDs and configuration.")
