"""Launch a modular RTN analysis from Python or a single Phoebe job."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from rtn.runtime import configure_native_environment

if __name__ == "__main__":
    configure_native_environment()

from .analyzer import Preparation, RTNAnalyzer
from .anderson_darling import DitheredAD
from .compare_data import read_json
from .images import ImageReader
from .run_logger import RunLogger
from .selection import NestedSelector, RefitSelection, ResidualSelector
from .solver_study import METHODS
from .visualization import RTNVisualizer


def build_analyzer(method="cpu", *, candidate_limit=None):
    """Edit this composition to change a component or one of its settings."""
    return RTNAnalyzer(
        reader=ImageReader(),
        classifier=DitheredAD(dither_seed=314159, significance_level=1.0),
        preparation=Preparation(block_pixels=256, clip_scale="pixel"),
        fitter=METHODS[method](components=5, candidate_limit=candidate_limit),
        selection=RefitSelection(selectors=(ResidualSelector(), NestedSelector())),
        visualizer=RTNVisualizer(normalization="counts"),
        logger=RunLogger(),
    )


def submit(method, walltime, arguments):
    """The fitter selects the partition, host CPU budget, GPU and interpreter."""
    if os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run directly inside an existing allocation")
    gpu = METHODS[method].requires_cuda
    resources = (["-p", "gpu", "-c", "4", "--gres=gpu:a100:1", "--mem=16G"]
                 if gpu else ["-p", "cpu", "-c", "8", "--mem=8G"])
    script = Path(__file__).with_name("jobs") / "analyzer.sh"
    result = subprocess.run(["sbatch", "--parsable", "--ntasks=1", "--time", walltime, *resources,
                             str(script), "cuda" if gpu else "cpu", *arguments],
                            check=True, text=True, capture_output=True)
    print("Submitted Slurm job", int(result.stdout.strip().split(";")[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Paper input directory, raw NPY or ordered FITS manifest")
    parser.add_argument("output", type=Path, help="Fresh run directory")
    parser.add_argument("--sensor", choices=("c4", "c5"))
    parser.add_argument("--method", choices=METHODS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepared", action="store_true", help="Reuse a prepared directory without rescreening")
    mode.add_argument("--replay", type=Path, help="Read the recipe and verify outputs against a previous run")
    parser.add_argument("--submit", action="store_true", help="Submit the appropriate single-task job on Phoebe")
    parser.add_argument("--time", default="00:40:00", help="Requested Slurm walltime")
    args = parser.parse_args()
    if args.replay and (args.sensor or args.method):
        parser.error("Replay takes the sensor and method from the recorded recipe")
    if args.prepared and args.sensor:
        parser.error("The prepared metadata determines the sensor")
    if not (args.replay or args.prepared or args.sensor):
        parser.error("Raw input requires --sensor")
    if args.output.exists():
        parser.error("Supply a fresh output directory")
    if not args.source.exists():
        parser.error("The input is unavailable")
    method = read_json(args.replay / "run.json")["recipe"]["method"] if args.replay else args.method or "cpu"
    if args.submit:
        resolved = method if args.replay else build_analyzer(method).fitter.method
        submit(resolved, args.time, [arg for arg in sys.argv[1:] if arg != "--submit"])
        return
    if args.replay:
        result = RTNAnalyzer.replay(args.replay, args.source, args.output)
    else:
        analyzer = build_analyzer(method)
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
