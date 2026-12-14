"""Record non-analyzer RTN stages launched by the allocated cluster entry point."""

import json
from pathlib import Path
import runpy
import sys

from codes.modular.cluster import Config
from rtn.tracking import link, track


def _option(arguments, name):
    for flag, value in zip(arguments, arguments[1:]):
        if flag == name:
            return value


def _workload(row, folder):
    """Only copy numeric workload counts and known public labels from RTN metadata."""
    try:
        meta = json.loads((folder / "metadata.json").read_text())
    except (OSError, ValueError):
        return
    if not isinstance(meta, dict):
        return
    if meta.get("sensor") in ("c4", "c5"):
        row["camera"] = meta["sensor"]
    if meta.get("backend") in ("cpu", "adam", "fused", "lm", "varpro", "trf", "gpu_codes", "gpu_codes_w0"):
        row["method"] = meta["backend"]
    if type(meta.get("candidate_count")) is int:
        row["candidates"] = meta["candidate_count"]
    if type(meta.get("workers")) is int:
        row.update(workers=meta["workers"], threads_per_worker=1)
    if type(meta.get("execution")) is dict and type(meta["execution"].get("pool_size")) is int:
        row["workers"] = meta["execution"]["pool_size"]
    if isinstance(meta.get("prepared"), str):
        try:
            meta = json.loads((folder / meta["prepared"] / "metadata.json").read_text())
        except (OSError, ValueError):
            return
    shape = meta.get("shape") if isinstance(meta, dict) else None
    if isinstance(shape, list) and len(shape) == 3 and all(type(n) is int and n > 0 for n in shape):
        row.update(frames=shape[0], blocks=1, pixels=shape[1] * shape[2])
        if row["stage"] in ("fit", "refine", "verify"):
            row["images_read"] = 0


def main():
    device, module, *arguments = sys.argv[1:]
    config = Config.load()
    config.require_allocation(cuda=device == "cuda", scheduled=True)
    name = module.rsplit(".", 1)[-1]
    stage = "fit" if name == "solver_study" else name.replace("_", "-")
    if name == "compare" and arguments[:1] in (["prepare"], ["fit"]):
        stage = arguments[0]
    target = _option(arguments, "--out") or _option(arguments, "--output")
    output = Path(target).absolute() if target else None
    if target and name == "solver_study":
        output = config.location("RESULTS_ROOT", Path(target))
    if output and stage in ("fit", "refine") and (output / "metadata.json").is_file():
        stage = "verify"
    with track(stage, "Check the stage and cohort before comparing elapsed times.",
               gpu=device == "cuda", workload=name.replace("_", " ")) as row:
        if output:
            link(config, row["run_id"], "results", output)
        cohort = _option(arguments, "--cohort")
        if cohort in ("full", "heldout", "controls"):
            row["cohort"] = cohort
        sys.argv = [module, *arguments]
        try:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        except SystemExit as error:
            if error.code not in (0, None):
                row.update(exit_code=error.code if type(error.code) is int else 1, end_reason="nonzero-exit")
                raise
        if output and output.is_dir():
            _workload(row, output)
        row["exit_code"] = 0


if __name__ == "__main__":
    main()
