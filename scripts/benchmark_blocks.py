"""Measure the two frozen 256 x 256 cohorts inside a single scheduler grant."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from codes.modular.cluster import Config, JobParser, allocation
from rtn.process_usage import finish_gpu_trace, gpu_receipt, gpu_summary as gpu_summary, monitor_gpu
from rtn.processing import public_ids, read, validate_row, write
from rtn.runtime import configure_native_environment
from rtn.tracking import link, spool

BLOCKS = {"c4": (999, 0, 14432), "c5": (10000, 256, 14526)}
METHODS = ("cpu", "trf", "lm", "varpro", "adam", "fused")


def check_input(reference, camera):
    frames, offset, count = BLOCKS[camera]
    source = reference / "prepared" / camera
    meta = json.loads((source / "metadata.json").read_text())
    if (meta["sensor"] != camera or meta["shape"] != [frames, 256, 256]
            or meta["origin"] != [offset, offset] or meta["candidate_count"] != count):
        raise ValueError("Unexpected paper block")
    for name in ("hist.npz", "screen.npz", "all_hist.npz"):
        with (source / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != meta["artifact_sha256"][name]:
                raise ValueError("Input archive has changed")
    return source


def measure(source, folder, method, workers, *, verified_scheduler=None):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = folder / method
    timing = folder / (method + ".timing.json")
    samples = folder / (method + ".gpu.csv")
    if out.exists() or timing.exists() or samples.exists():
        raise FileExistsError("Use a fresh benchmark destination")
    monitor = monitor_gpu(samples, verified_scheduler=verified_scheduler) if method != "cpu" else None
    gpu = None
    try:
        start = time.perf_counter()
        with subprocess.Popen([sys.executable, "-m", "codes.modular.main", str(source), str(out),
                               "--prepared", "--method", method],
                              env=dict(os.environ, RTN_EXTERNAL_GPU_MONITOR="1")) as process:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.perf_counter() - start
    finally:
        if monitor is not None:
            try:
                gpu = finish_gpu_trace(monitor, samples)
                gpu_fields = gpu_receipt(samples, gpu)
            except (OSError, RuntimeError, ValueError, StopIteration, subprocess.SubprocessError):
                # Preserve wait4 accounting even if only a partial trace survived.
                gpu = None
    data = {"seconds": elapsed, "cpus": workers, "exit_code": process.returncode,
            "cpu_seconds": usage.ru_utime + usage.ru_stime, "max_rss_kib": usage.ru_maxrss}
    if gpu is not None:
        data["gpu"] = gpu
    elif monitor is not None:
        data["gpu_trace_status"] = "incomplete"
    if (out / "processing.jsonl").is_file():
        record, = read(out / "processing.jsonl")
        # wait4 includes interpreter startup and shutdown. Keep one process row.
        record.update(elapsed_s=elapsed, cpu_s=data["cpu_seconds"], avg_cpus=data["cpu_seconds"] / elapsed,
                      exit_code=data["exit_code"])
        if gpu is not None:
            record.update(gpu_fields)
        if record["status"] == "completed":
            if process.returncode:
                record.update(status="failed", end_reason="nonzero-exit")
            elif monitor is not None and gpu is None:
                record.update(status="failed", end_reason="gpu-trace-failed")
        validate_row(record)
        config = Config.load()
        data.update(public_ids(record))
        write(out / "processing.jsonl", [record])
        write(spool(config) / (record["run_id"] + ".run"), [record])
        link(config, record["run_id"], "timing", timing)
        if monitor is not None:
            link(config, record["run_id"], "gpu", samples)
    timing.write_text(json.dumps(data, indent=2) + "\n")
    if process.returncode:
        raise RuntimeError("Analyzer failed")
    if monitor is not None and gpu is None:
        raise RuntimeError("Incomplete GPU trace")
    print(method, folder.name, round(elapsed, 2), "seconds", flush=True)


def main():
    parser = JobParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory under RESULTS_ROOT")
    parser.add_argument("methods", choices=METHODS, nargs="+")
    parser.add_argument("--cameras", choices=BLOCKS, nargs="+", default=list(BLOCKS))
    args = parser.parse_args()
    if "cpu" in args.methods and len(args.methods) > 1:
        parser.error("Use separate CPU and GPU allocations")
    config = Config.load()
    scheduler = config.require_allocation(cuda="cpu" not in args.methods, scheduled=True)
    if not os.getenv("RTN_SUBMITTED_COMMIT"):
        parser.error("Pass RTN_SUBMITTED_COMMIT from the submitting checkout")
    workers = allocation()
    configure_native_environment()
    reference = config.path("REFERENCE")
    if reference is None:
        parser.error("Configure a frozen REFERENCE directory")
    root = config.result_path(args.output)
    for camera in args.cameras:
        source = check_input(reference, camera)
        for method in args.methods:
            measure(source, root / camera, method, workers, verified_scheduler=scheduler)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"Block benchmark failed ({type(error).__name__}). Check the run receipt.")
