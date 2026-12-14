"""Read a scheduler record without exporting job identifiers or free text."""

import json
import os
import re
import subprocess
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path


_PBS_ID = r"[0-9]+(?:\[[0-9]*\])?"
_SLURM_ID = r"[0-9]+(?:_[0-9]+)?"
_SLURM_FIELDS = (
    "JobID%100", "State%40", "ElapsedRaw", "TimelimitRaw", "TotalCPU",
    "AllocCPUS", "ReqCPUS", "ReqNodes", "ReqMem", "ReqTRES", "AllocTRES",
    "MaxRSS", "ExitCode", "Submit", "Start", "End",
)
_SLURM_STATES = {
    "PENDING": ("queued", "pending"),
    "CONFIGURING": ("queued", "configuring"),
    "REQUEUED": ("queued", "requeued"),
    "REQUEUE_FED": ("queued", "requeued"),
    "REQUEUE_HOLD": ("queued", "held"),
    "SPECIAL_EXIT": ("queued", "held"),
    "RUNNING": ("running", "running"),
    "COMPLETING": ("running", "exiting"),
    "RESIZING": ("running", "resizing"),
    "STAGE_OUT": ("running", "stage-out"),
    "STOPPED": ("running", "suspended"),
    "SUSPENDED": ("running", "suspended"),
    "COMPLETED": ("completed", "normal-exit"),
    "FAILED": ("failed", "nonzero-exit"),
    "OUT_OF_MEMORY": ("failed", "out-of-memory"),
    "NODE_FAIL": ("failed", "node-failure"),
    "BOOT_FAIL": ("failed", "boot-failure"),
    "DEADLINE": ("failed", "deadline"),
    "PREEMPTED": ("failed", "preempted"),
    "REVOKED": ("cancelled", "revoked"),
    "CANCELLED": ("cancelled", "cancelled"),
    "TIMEOUT": ("timeout", "walltime-limit"),
}
_PBS_STATES = {
    "Q": ("queued", "queued"),
    "H": ("queued", "held"),
    "W": ("queued", "waiting"),
    "T": ("queued", "transiting"),
    "R": ("running", "running"),
    "E": ("running", "exiting"),
    "B": ("running", "array-running"),
    "S": ("running", "suspended"),
    "U": ("running", "suspended"),
    "M": ("unknown", "moved"),
}
_UNAVAILABLE = {"status": "unknown", "end_reason": "accounting-unavailable"}
_UNKNOWN_STATE = ("unknown", "unrecognized-state")
_TERMINAL = {"completed", "failed", "cancelled", "timeout"}


def _integer(value, *, signed=False):
    raw = str(value).strip()
    if re.fullmatch(r"-?[0-9]{1,15}" if signed else r"[0-9]{1,15}", raw):
        return int(raw)
    return None


def _seconds(value):
    """Handle seconds, H:M:S, Slurm M:S and D-H:M:S with fractional seconds."""
    if (number := _integer(value)) is not None:
        return number
    match = re.fullmatch(
        r"(?:(?:(\d{1,6})-)?(\d{1,6}):)?([0-5]?\d):([0-5]?\d)(\.\d{1,6})?",
        str(value).strip(),
    )
    if match is None:
        return None
    days, hours, minutes, seconds, fraction = match.groups()
    whole = int(days or 0) * 86400 + int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)
    return whole + float(fraction) if fraction else whole


def _memory_mib(value, *, default_unit="b"):
    raw = str(value).strip().lower()
    match = re.fullmatch(r"([0-9]{1,15}(?:\.[0-9]{1,6})?)\s*([kmgtpe]?)(?:i?[bw])?",
                         raw)
    if match is None:
        return None
    number, unit = match.groups()
    if not unit and raw[-1].isdigit():
        unit = default_unit
    multiplier = 8 if raw.endswith("w") else 1
    power = "bkmgtpe".index(unit or "b")
    return float(number) * multiplier * 1024 ** (power - 2)


def _date(value):
    raw = str(value).strip()
    if (stamp := _integer(raw)) is not None:
        if stamp == 0:
            return None
        try:
            return datetime.fromtimestamp(stamp, timezone.utc)
        except (ValueError, OverflowError, OSError):
            return None
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?", raw):
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        else:
            parsed = parsedate_to_datetime(raw)
        if parsed.year <= 1970:
            return None
        return (parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None
                else parsed.astimezone(timezone.utc))
    except (ValueError, OverflowError):
        return None


def _metrics(status, reason, *, started=None, finished=None, submitted=None, **fields):
    record = {"status": status, "end_reason": reason}
    record.update({key: value for key, value in fields.items() if value is not None})
    if started is not None:
        record["started_utc"] = started.isoformat().replace("+00:00", "Z")
        if submitted is not None and started >= submitted:
            record["queue_s"] = (started - submitted).total_seconds()
    if finished is not None and (started is None or finished >= started):
        record["finished_utc"] = finished.isoformat().replace("+00:00", "Z")
    if fields.get("elapsed_s") and fields.get("cpu_s") is not None:
        record["avg_cpus"] = round(fields["cpu_s"] / fields["elapsed_s"], 4)
        if fields.get("cpus"):
            record["cpu_pct"] = round(100 * fields["cpu_s"] / fields["elapsed_s"] / fields["cpus"], 4)
    return record


def _pbs_end(record, exit_code):
    comment = str(record.get("comment", "")).casefold()
    walltime_limit = re.search(r"wall ?time.*(?:exceed|limit reached)|exceed.*wall ?time", comment)
    if exit_code == -29 or walltime_limit:
        return "timeout", "walltime-limit"
    if re.search(r"(?:\bdeleted by\b|\bjob (?:deleted|cancelled|canceled)\b|\bqdel\b)", comment):
        return "cancelled", "cancelled"
    if exit_code == -30:
        return "failed", "out-of-memory"
    if exit_code == -31:
        return "failed", "cpu-time-limit"
    if exit_code is None:
        return "unknown", "exit-status-unavailable"
    if exit_code == 0:
        return "completed", "normal-exit"
    return "failed", "nonzero-exit"


def _pbs_resources(values):
    # Resource_List usually contains job totals. Fall back to the requested chunks.
    chunks = []
    if isinstance(values.get("select"), str):
        for chunk in values["select"].split("+"):
            count, *traits = chunk.split(":")
            if "=" in count:
                traits.insert(0, count)
                count = "1"
            parts = dict(part.split("=", 1) for part in traits if "=" in part)
            chunks.append((_integer(count), parts))
    result = {}
    for name, parse in (("ncpus", _integer), ("mem", _memory_mib), ("ngpus", _integer)):
        total = parse(values.get(name))
        if total is None and chunks:
            requests = [(count, parse(parts.get(name))) for count, parts in chunks]
            if all(count is not None and value is not None for count, value in requests):
                total = sum(count * value for count, value in requests)
        result[name] = total
    return result


def _pbs_record(output, number):
    data = json.loads(output)
    jobs = data.get("Jobs") if isinstance(data, dict) else None
    if not isinstance(jobs, dict):
        return dict(_UNAVAILABLE)
    matches = [row for key, row in jobs.items() if key.split(".", 1)[0] == number]
    if len(matches) != 1 or not isinstance(matches[0], dict):
        return dict(_UNAVAILABLE)
    job = matches[0]
    requested = job.get("Resource_List")
    requested = requested if isinstance(requested, dict) else {}
    used = job.get("resources_used")
    used = used if isinstance(used, dict) else {}
    state = job.get("job_state")
    exit_code = _integer(job.get("Exit_status"), signed=True)
    ended = state in ("F", "X", "C")
    status, reason = _pbs_end(job, exit_code) if ended else _PBS_STATES.get(str(state), _UNKNOWN_STATE)
    resources = _pbs_resources(requested)
    peak_ram = _memory_mib(used.get("mem"))
    return _metrics(
        status, reason, reserved_s=_seconds(requested.get("walltime")),
        elapsed_s=_seconds(used.get("walltime")), cpu_s=_seconds(used.get("cput")),
        cpus=resources["ncpus"], gpus=resources["ngpus"], ram_mib=resources["mem"],
        peak_ram_mib=peak_ram, ram_metric="pbs-resources-used-mem" if peak_ram is not None else None,
        exit_code=exit_code if ended else None,
        started=_date(job.get("stime")) if status != "queued" else None,
        submitted=_date(job.get("qtime")) or _date(job.get("ctime")),
        finished=_date(job.get("obittime")) if ended else None,
    )


def _tres(raw):
    return dict(part.split("=", 1) for part in raw.split(",") if "=" in part)


def _slurm_ram(job, requested):
    if (total := _memory_mib(requested.get("mem"), default_unit="m")) is not None:
        return total or None
    raw = job["ReqMem"].strip()
    suffix = raw[-1:].lower()
    if suffix in ("c", "n"):
        count = _integer(job["ReqCPUS"] if suffix == "c" else job["ReqNodes"])
        amount = _memory_mib(raw[:-1], default_unit="m")
        return amount * count if amount and count else None
    return _memory_mib(raw, default_unit="m") or None


def _slurm_gpus(tres):
    if (count := _integer(tres.get("gres/gpu"))) is not None:
        return count
    typed = [_integer(value) for key, value in tres.items() if key.startswith("gres/gpu:")]
    return sum(typed) if typed and all(value is not None for value in typed) else None


def _slurm_record(output, number):
    fields = [field.split("%", 1)[0] for field in _SLURM_FIELDS]
    rows = [dict(zip(fields, row)) for line in output.splitlines()
            if len(row := line.split("|")) == len(fields)]
    matches = [row for row in rows if row["JobID"].strip() == number]
    if len(matches) != 1:
        return dict(_UNAVAILABLE)
    job = matches[0]
    step_id = re.compile(re.escape(number) + r"\.(?:batch|extern|interactive|[0-9]+)")
    matching_rows = [row for row in rows if row is job or step_id.fullmatch(row["JobID"].strip())]
    measurements = [_memory_mib(row["MaxRSS"], default_unit="k") for row in matching_rows]
    peak_ram = max(filter(None, measurements), default=None)
    state = re.match(r"[A-Z_]+", job["State"].strip())
    status, reason = _SLURM_STATES.get(state[0] if state else "", _UNKNOWN_STATE)
    requested = _tres(job["ReqTRES"])
    allocated = _tres(job["AllocTRES"])
    gpus = _slurm_gpus(allocated)
    code, _, signal = job["ExitCode"].partition(":")
    exit_code = _integer(code)
    if _integer(signal):
        if status == "failed" and reason == "nonzero-exit":
            reason = "signal"
        exit_code = None
    started = _date(job["Start"]) if status in _TERMINAL or status == "running" else None
    elapsed = _integer(job["ElapsedRaw"])
    cpu = _seconds(job["TotalCPU"])
    limit_minutes = _integer(job["TimelimitRaw"])
    return _metrics(
        status, reason, reserved_s=limit_minutes * 60 if limit_minutes else None,
        elapsed_s=elapsed if elapsed or started else None,
        cpu_s=cpu if cpu or (status == "completed" and peak_ram is not None) else None,
        cpus=_integer(job["AllocCPUS"]) or _integer(job["ReqCPUS"]),
        gpus=gpus if gpus is not None else _slurm_gpus(requested), ram_mib=_slurm_ram(job, requested),
        peak_ram_mib=peak_ram, ram_metric="slurm-max-task-rss" if peak_ram is not None else None,
        exit_code=exit_code if status in _TERMINAL else None,
        started=started, submitted=_date(job["Submit"]),
        finished=_date(job["End"]) if status in _TERMINAL else None,
    )


def read_job(scheduler, number, *, bin_dir=None):
    """Return sanitized scheduler metrics for one job or one array task.

    Identifiers have no server or step suffix. A missing command or record yields
    an unknown status. Missing metrics are omitted, including unavailable usage.
    """
    number = str(number)
    if scheduler == "pbs" and re.fullmatch(_PBS_ID, number):
        command = ["qstat", "-xf", "-F", "json"]
        if "[" in number and not number.endswith("[]"):
            command.append("-t")
        command.append(number)
        parse = _pbs_record
    elif scheduler == "slurm" and re.fullmatch(_SLURM_ID, number):
        command = ["sacct", "--noheader", "--parsable2", "--jobs", number,
                   "--format", ",".join(_SLURM_FIELDS)]
        parse = _slurm_record
    else:
        raise ValueError("unsupported scheduler or invalid job number")
    if bin_dir is not None:
        command[0] = str(Path(bin_dir).absolute() / command[0])
    environment = dict(os.environ, LC_ALL="C", TZ="UTC", SLURM_TIME_FORMAT="standard")
    try:
        result = subprocess.run(command, capture_output=True, check=True, text=True,
                                encoding="utf-8", errors="replace", env=environment, timeout=15)
        return parse(result.stdout, number)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return dict(_UNAVAILABLE)
