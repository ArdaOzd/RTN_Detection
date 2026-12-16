"""Keep allocation handles private. Only validated, public records leave the spool."""

from contextlib import contextmanager
from collections import defaultdict
import fcntl
import os
from pathlib import Path
import re
import sys

from .accounting import read_job
from .processing import FINAL, SITES, read, revision, utc, uuid7, valid_id, validate_row, write


def spool(config):
    return config.path("RESULTS_ROOT") / ".processing"


def by_id(config, uid):
    return spool(config) / "by-id" / valid_id(uid)


def link(config, uid, role, target):
    """Keep local paths in private symlinks. Never redirect an existing link."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,80}", role):
        raise ValueError("Invalid artifact role")
    directory = by_id(config, uid)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / role
    relative = os.path.relpath(target, directory)
    try:
        path.symlink_to(relative)
    except FileExistsError:
        if not path.is_symlink() or os.readlink(path) != relative:
            raise ValueError("Artifact role already in use") from None


@contextmanager
def locked(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def experiment_id(default=None):
    return valid_id(os.getenv("RTN_EXPERIMENT_ID") or default or uuid7())


def require_submitted_revision(row):
    """Check the execution revision inside track so a mismatch leaves a failed receipt."""
    submitted = os.getenv("RTN_SUBMITTED_COMMIT")
    if not submitted or row.get("source_dirty", True) or row.get("commit") != submitted:
        row["end_reason"] = "source-drift"
        raise RuntimeError("The execution checkout differs from submission")


def job_record(config, stage, note, **fields):
    return dict(kind="job", experiment_id=experiment_id(), run_id=uuid7(),
                site=SITES[config.scheduler], scheduler=config.scheduler, date=utc()[:10],
                stage=stage, status="queued", end_reason="submitted", note=note, **fields)


def save_job(config, row, number):
    validate_row(row)
    if number is not None:
        pattern = r"\d+(?:\[\d+\])?" if row["scheduler"] == "pbs" else r"\d+(?:_\d+)?"
        if not re.fullmatch(pattern, number):
            raise ValueError("Use a numeric scheduler job or array task number")
    path = spool(config) / (row["run_id"] + ".job")
    write(path, [{"number": number, "row": row}])
    link(config, row["experiment_id"], row["run_id"], by_id(config, row["run_id"]))
    link(config, row["run_id"], "accounting", path)


def register(config, number, stage, note, **fields):
    """Match successive steps in the same reservation, including array tasks."""
    directory = spool(config)
    with locked(directory):
        for path in directory.glob("*.job"):
            receipt, = read(path)
            row = receipt["row"]
            if receipt["number"] == number and row["scheduler"] == config.scheduler:
                if experiment_id(row["experiment_id"]) != row["experiment_id"]:
                    raise ValueError("Job already belongs to a different experiment")
                return row
        row = job_record(config, stage, note, **fields)
        save_job(config, row, number)
        return row


def allocation_ids(config, scheduler, stage):
    if os.getenv("RTN_JOB_ID"):
        return dict(job_id=valid_id(os.environ["RTN_JOB_ID"]),
                    experiment_id=valid_id(os.environ["RTN_EXPERIMENT_ID"]))
    if scheduler == "pbs":
        number = os.environ["PBS_JOBID"].partition(".")[0]
    elif "SLURM_ARRAY_TASK_ID" in os.environ:
        number = os.environ["SLURM_ARRAY_JOB_ID"] + "_" + os.environ["SLURM_ARRAY_TASK_ID"]
    else:
        number = os.environ["SLURM_JOB_ID"]
    if config.scheduler == "local":
        from codes.modular.cluster import Config
        config = Config(config.file, {**config.values, "SCHEDULER": scheduler})
    job = register(config, number, stage, "Include startup and all child processes in the reservation.")
    return dict(job_id=job["run_id"], experiment_id=job["experiment_id"])


@contextmanager
def track(stage, note, *, gpu=False, output=None, previous=None, config=None, **fields):
    """Capture one process even if it raises. Collection resolves abrupt scheduler kills."""
    from codes.modular.cluster import Config, active_scheduler
    from .process_usage import ProcessUsage

    config = config or Config.load()
    scheduler = active_scheduler()
    previous = previous or {}
    if scheduler:
        ids = allocation_ids(config, scheduler, stage)
        fields["scheduler"] = scheduler
    else:
        ids = {"experiment_id": experiment_id(previous.get("experiment_id"))}
    if previous.get("run_id"):
        fields["replay_of"] = previous["run_id"]
    start = utc()
    row = dict(kind="run", run_id=uuid7(), site=SITES.get(scheduler, "local"), stage=stage,
               note=note, started_utc=start, date=start[:10], status="running", end_reason="running",
               **ids, **fields, **revision())
    indexed = (scheduler or output is None or
               Path(output).resolve().is_relative_to(config.path("RESULTS_ROOT").resolve()))
    path = spool(config) / (row["run_id"] + ".run")

    def save():
        validate_row(row)
        if output is not None:
            write(Path(output) / "processing.jsonl", [row])
        if indexed:
            write(path, [row])

    save()
    if scheduler:
        print("RTN experiment", row["experiment_id"], "job", row["job_id"], "run", row["run_id"],
              "commit", row.get("commit", "unknown"), file=sys.stderr, flush=True)
    if indexed:
        uid = row["run_id"]
        link(config, uid, "receipt", path)
        link(config, row["experiment_id"], uid, by_id(config, uid))
        if "job_id" in row:
            link(config, row["job_id"], uid, by_id(config, uid))
            for role in ("stdout", "stderr"):
                shared = by_id(config, row["job_id"]) / role
                if shared.is_symlink():
                    link(config, uid, role, shared)
        if output is not None:
            link(config, uid, "results", output)
    usage = ProcessUsage(gpu=gpu)
    try:
        with usage:
            yield row
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt):
            row.update(status="cancelled", end_reason="interrupted")
        else:
            row.update(status="failed", end_reason=row.get("end_reason") if row["end_reason"] != "running"
                       else "process-error")
        raise
    else:
        row.update(status="completed", end_reason="normal-exit")
    finally:
        row.update(finished_utc=utc(), **usage.summary())
        save()


def collect(config):
    """Read each job once, caching final accounting before it expires on the scheduler."""
    directory = spool(config)
    jobs = {}
    for path in sorted(directory.glob("*.job")):
        receipt, = read(path)
        row, number = receipt["row"], receipt["number"]
        validate_row(row)
        if row["status"] not in FINAL and number:
            scheduler = row["scheduler"]
            result = read_job(scheduler, number, bin_dir=config.path(scheduler.upper() + "_BIN"))
            row.update(result)
            if row["status"] in FINAL:
                save_job(config, row, number)
        jobs[row["run_id"]] = row
    rows = list(jobs.values())
    grouped = defaultdict(list)
    for path in sorted(directory.glob("*.run")):
        row, = read(path)
        if "job_id" in row:
            job = jobs[row["job_id"]]
            grouped[row["job_id"]].append(row)
            if job["status"] in FINAL and row["status"] == "running":
                if job["status"] == "completed":
                    row.update(status="unknown", end_reason="missing-final-receipt")
                else:
                    row.update(status=job["status"], end_reason=job["end_reason"])
            for key in ("cpus", "gpus"):
                if key in job:
                    row[key] = job[key]
            if row.get("cpus") and "avg_cpus" in row:
                row["cpu_pct"] = round(100 * row["avg_cpus"] / row["cpus"], 4)
        rows.append(row)
    for uid, job in jobs.items():
        children = grouped[uid]
        commits = {(r.get("commit"), r.get("source_dirty")) for r in children}
        if len(commits) == 1:
            commit, dirty = commits.pop()
            if commit and dirty is not None:
                job.update(commit=commit, source_dirty=dirty)
        if len(children) == 1:
            for key in ("camera", "method", "workload", "blocks", "pixels", "frames", "images_read", "candidates"):
                if key in children[0]:
                    job.setdefault(key, children[0][key])
    return rows
