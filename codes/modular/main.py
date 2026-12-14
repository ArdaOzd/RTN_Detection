"""Launch a modular RTN analysis locally or in a Slurm or OpenPBS allocation."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

from rtn.runtime import configure_native_environment
from rtn.accounting import _memory_mib, _seconds
from rtn.processing import revision
from rtn.tracking import job_record, link, save_job

if __name__ == "__main__":
    configure_native_environment()

from .analyzer import Preparation, RTNAnalyzer
from .anderson_darling import DitheredAD
from .cluster import ROOT, Config
from .compare_data import read_json
from .images import ImageReader
from .run_logger import RunLogger
from .selection import NestedSelector, RefitSelection, ResidualSelector
from .solver_study import METHODS
from .visualization import RTNVisualizer


def build_analyzer(method="cpu", *, candidate_limit=None, npy_layout="auto"):
    """Edit this composition to change a component or one of its settings."""
    return RTNAnalyzer(
        reader=ImageReader(npy_layout=npy_layout),
        classifier=DitheredAD(dither_seed=314159, significance_level=1.0),
        preparation=Preparation(block_pixels=256, clip_scale="pixel"),
        fitter=METHODS[method](components=5, candidate_limit=candidate_limit),
        selection=RefitSelection(selectors=(ResidualSelector(), NestedSelector())),
        visualizer=RTNVisualizer(normalization="counts"),
        logger=RunLogger(),
    )


def submit(method, walltime, arguments, *, config=None, cpus=None):
    """Request the resource profile dictated by the fitter."""
    config = Config.load() if config is None else config
    gpu = METHODS[method].requires_cuda
    script = Path(__file__).with_name("jobs") / "analyzer.sh"
    if config.scheduler == "local":
        raise RuntimeError("Select PBS or Slurm before submission")
    stage = "replay" if "--replay" in arguments else "fit-refine" if "--prepared" in arguments else "analyze"
    cpus, memory, walltime = config.request(cuda=gpu, walltime=walltime, cpus=cpus)
    record = job_record(config, stage, "Include interpreter startup and input verification.",
                        method=method, cpus=cpus, gpus=int(gpu), ram_mib=_memory_mib(memory, default_unit="m"))
    if source := revision():
        record["submitted_commit"] = source["commit"]
    if re.fullmatch(r"\d+:[0-5]\d:[0-5]\d", walltime):
        record["reserved_s"] = _seconds(walltime)
    if "--sensor" in arguments:
        record["camera"] = arguments[arguments.index("--sensor") + 1]
    ids = [record["experiment_id"], record["run_id"]]
    command = config.submission(script, [str(ROOT), str(config.file), *ids, "cuda" if gpu else "cpu", *arguments],
                                cuda=gpu, walltime=walltime, cpus=cpus)
    # Both schedulers default their output files to the submission directory.
    logs = config.path("RESULTS_ROOT") / "scheduler-logs"
    logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    for role, flag in (("stdout", "-o"), ("stderr", "-e")):
        filename = record["run_id"] + "." + role
        command[1:1] = [flag, filename]
        link(config, record["run_id"], role, logs / filename)
    save_job(config, record, None)
    try:
        result = subprocess.run(command, cwd=logs, check=True, text=True, capture_output=True)
    except (OSError, subprocess.SubprocessError):
        record.update(status="failed", end_reason="submission-error")
        save_job(config, record, None)
        raise
    job = re.match(r"\s*(\d+)(?:[.;]|\s*$)", result.stdout)
    if job is not None:
        save_job(config, record, job[1])
        print(f"Submitted {config.scheduler} job", job[1])
    else:
        record.update(status="unknown", end_reason="missing-job-number")
        save_job(config, record, None)
        print(f"The {config.scheduler} scheduler accepted the job, but the job ID was unavailable")
    print("Experiment", ids[0], "job UUID", ids[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Paper input directory, raw NPY or FITS manifest, relative to DATA_ROOT if set")
    parser.add_argument("output", type=Path, help="Fresh run directory, relative to RESULTS_ROOT (default: runs)")
    parser.add_argument("--sensor", choices=("c4", "c5"))
    parser.add_argument("--npy-layout", choices=("frames-first", "frames-last"),
                        help="Override the default frames-last for *_1q1b.npy, frames-first for other NPY files")
    parser.add_argument("--method", choices=METHODS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepared", action="store_true", help="Reuse a prepared directory without rescreening")
    mode.add_argument("--replay", type=Path, help="Read the recipe and verify outputs against a previous run")
    parser.add_argument("--config", type=Path, help="Override the project .config file")
    parser.add_argument("--submit", action="store_true", help="Submit a job to the configured scheduler")
    parser.add_argument("--time", help="Override the configured walltime for submission")
    parser.add_argument("--cpus", type=int, help="Explicit CPU count for this submission, overriding the profile and cap")
    args = parser.parse_args()
    if args.cpus is not None and (not args.submit or args.cpus < 1):
        parser.error("--cpus requires --submit and a positive CPU count")
    try:
        config = Config.load(args.config)
    except ValueError as error:
        parser.error(str(error))
    if args.config:
        os.environ["RTN_CONFIG"] = str(config.file)
    args.source = config.location("DATA_ROOT", args.source)
    args.output = config.location("RESULTS_ROOT", args.output)
    if args.replay:
        args.replay = config.location("RESULTS_ROOT", args.replay)
    if args.replay and (args.sensor or args.method):
        parser.error("Replay takes the sensor and method from the recorded recipe")
    if args.prepared and args.sensor:
        parser.error("The prepared metadata determines the sensor")
    if args.npy_layout and (args.prepared or args.replay or args.source.suffix.lower() != ".npy"):
        parser.error("--npy-layout only applies to a new raw NPY analysis")
    if not (args.replay or args.prepared or args.sensor):
        parser.error("Raw input requires --sensor")
    if args.output.exists():
        parser.error("Supply a fresh output directory")
    if not args.source.exists():
        parser.error("The input is unavailable")
    if args.replay:
        saved = read_json(args.replay / "run.json")
        method = saved["recipe"]["method"]
        if saved.get("experiment_id"):
            os.environ.setdefault("RTN_EXPERIMENT_ID", saved["experiment_id"])
    else:
        method = args.method or "cpu"
    if args.submit:
        arguments = [str(args.source), str(args.output)]
        if args.replay:
            arguments.extend(("--replay", str(args.replay)))
        else:
            arguments.extend(("--method", method))
            if args.prepared:
                arguments.append("--prepared")
            else:
                arguments.extend(("--sensor", args.sensor))
                if args.npy_layout:
                    arguments.extend(("--npy-layout", args.npy_layout))
        submit(method, args.time, arguments, config=config, cpus=args.cpus)
        return
    try:
        config.require_allocation(cuda=METHODS[method].requires_cuda)
    except RuntimeError as error:
        parser.error(str(error))
    if args.replay:
        result = RTNAnalyzer.replay(args.replay, args.source, args.output)
    else:
        analyzer = build_analyzer(method, npy_layout=args.npy_layout or "auto")
        if args.prepared:
            result = analyzer.run_prepared(args.source, args.output)
        else:
            result = analyzer.run(args.source, args.output, sensor=args.sensor)
    print("Final classes", read_json(result.final / "metadata.json")["class_counts"]["final"])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Keep machine-specific paths, file names and scheduler diagnostics out of job logs.
        sys.exit(f"Analysis failed ({type(error).__name__}). Check the run record and input settings.")
