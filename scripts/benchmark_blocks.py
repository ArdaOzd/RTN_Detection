"""Measure the two frozen 256 x 256 cohorts inside a single scheduler grant."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from codes.modular.cluster import Config, allocation
from rtn.processing import public_ids, read, validate_row, write
from rtn.runtime import configure_native_environment
from rtn.tracking import link, spool

BLOCKS = {"c4": (999, 0, 14432), "c5": (10000, 256, 14526)}
METHODS = ("cpu", "trf", "lm", "varpro", "adam", "fused")
GPU_FIELDS = "name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw"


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


def monitor_gpu(path):
    # Avoid attributing other users' activity to this job on multi-GPU nodes.
    ids = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
    if not ids:
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"], text=True
        ).splitlines()
        if len(devices) != 1:
            raise RuntimeError("Cannot identify a unique allocated GPU for sampling")
        ids = devices[0].strip()
    with path.open("x") as stream:
        return subprocess.Popen(["nvidia-smi", "--id", ids, "--loop-ms=250",
                                 "--query-gpu=" + GPU_FIELDS, "--format=csv,noheader,nounits"],
                                stdout=stream, stderr=subprocess.DEVNULL)


def gpu_summary(path):
    with path.open() as stream:
        rows = [r for r in csv.reader(stream, skipinitialspace=True) if r]
    if not rows or any(len(r) != 7 or r[:2] != rows[0][:2] for r in rows):
        raise ValueError("Missing or inconsistent GPU telemetry")
    busy = [float(r[2]) for r in rows]
    if any(not 0 <= v <= 100 for v in busy):
        raise ValueError("Invalid GPU utilization")
    return {"model": rows[0][0], "driver": rows[0][1], "samples": len(rows),
            "mean_pct": sum(busy) / len(busy), "peak_pct": max(busy),
            "peak_memory_mib": max(float(r[4]) for r in rows)}


def measure(source, folder, method, workers):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = folder / method
    timing = folder / (method + ".timing.json")
    samples = folder / (method + ".gpu.csv")
    if out.exists() or timing.exists() or samples.exists():
        raise FileExistsError("Use a fresh benchmark destination")
    monitor = monitor_gpu(samples) if method != "cpu" else None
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
            monitor.terminate()
            monitor.wait(timeout=10)
    data = {"seconds": elapsed, "cpus": workers, "exit_code": process.returncode,
            "cpu_seconds": usage.ru_utime + usage.ru_stime, "max_rss_kib": usage.ru_maxrss}
    if monitor is not None:
        data["gpu"] = gpu_summary(samples)
    if (out / "processing.jsonl").is_file():
        record, = read(out / "processing.jsonl")
        # wait4 includes interpreter startup and shutdown. Keep one process row.
        record.update(elapsed_s=elapsed, cpu_s=data["cpu_seconds"], avg_cpus=data["cpu_seconds"] / elapsed,
                      exit_code=data["exit_code"])
        if monitor is not None:
            gpu = data["gpu"]
            with samples.open() as stream:
                total = float(next(csv.reader(stream))[5])
            record.update(gpu_model=gpu["model"], gpu_avg_pct=gpu["mean_pct"], gpu_peak_pct=gpu["peak_pct"],
                          gpu_sample_ms=250, peak_vram_mib=gpu["peak_memory_mib"], vram_mib=total)
            if gpu["peak_pct"] > 0:
                record["gpus_used"] = 1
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
    print(method, folder.name, round(elapsed, 2), "seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory under RESULTS_ROOT")
    parser.add_argument("methods", choices=METHODS, nargs="+")
    parser.add_argument("--cameras", choices=BLOCKS, nargs="+", default=list(BLOCKS))
    args = parser.parse_args()
    if "cpu" in args.methods and len(args.methods) > 1:
        parser.error("Use separate CPU and GPU allocations")
    config = Config.load()
    config.require_allocation(cuda="cpu" not in args.methods, scheduled=True)
    workers = allocation()
    configure_native_environment()
    reference = config.path("REFERENCE")
    if reference is None:
        parser.error("Configure a frozen REFERENCE directory")
    root = config.location("RESULTS_ROOT", args.output)
    for camera in args.cameras:
        source = check_input(reference, camera)
        for method in args.methods:
            measure(source, root / camera, method, workers)


if __name__ == "__main__":
    main()
