"""Fit ordered acquisitions in one allocation, screening at most one ahead.

Start with --prepared DIR, followed by any number of --mapped SENSOR NPY or
--prepared DIR arguments. A mapped source may also be a restored paper tile.
As in main, input paths use DATA_ROOT and the fresh output uses RESULTS_ROOT.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter

from rtn.processing import read, revision, utc, valid_id, validate_row
from rtn.runtime import configure_native_environment, spawn_environment
from rtn.tracking import link

if __name__ == "__main__":
    configure_native_environment()

from .archive_cache import reuse_prepared
from .cluster import Config, DEFAULT_CPU_LIMIT, allocation, limit_allocation
from .compare_data import save_json
from .main import build_analyzer
from .solver_study import METHODS
from .worker_pool import reuse_fit_pool


@contextmanager
def _trace_device(output, enabled, report):
    """Cover startup, waits between acquisitions and shutdown, including idle samples."""
    if not enabled:
        yield
        return
    from scripts.benchmark_blocks import gpu_summary, monitor_gpu
    trace = output / "gpu.csv"
    monitor = monitor_gpu(trace)
    try:
        yield
    finally:
        monitor.terminate()
        monitor.wait(timeout=10)
        if trace.stat().st_size:
            report["gpu"] = {**gpu_summary(trace), "sample_ms": 250}


@dataclass(frozen=True)
class Acquisition:
    source: Path
    output: Path
    sensor: str | None

    @property
    def prepared(self):
        return self.output / "screen" / "prepared" if self.sensor else self.source


def _require_revision():
    source = revision()
    if source.get("source_dirty", True) or source["commit"] != os.getenv("RTN_SUBMITTED_COMMIT"):
        raise RuntimeError("The execution checkout differs from submission")
    return source["commit"]


def _fit(channel, method, cpus):
    with channel, limit_allocation(cpus), reuse_fit_pool(), reuse_prepared():
        analyzer = build_analyzer(method)
        while True:
            try:
                prepared, output = channel.recv()
            except EOFError:
                return
            _require_revision()
            analyzer.run_prepared(prepared, output)
            channel.send(True)


def _screen(item):
    # This process owns its environment. Use the same interpreter and native
    # dependencies as the fit without opening a second CUDA context.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from scripts.benchmark_memmap import main as screen

    screen([str(item.source), str(item.output / "screen"), "--sensor", item.sensor, "--workers", "1"])


def _child(operation, *args):
    try:
        operation(*args)
    except Exception as error:
        # Multiprocessing would otherwise log the full traceback and input paths.
        sys.exit(f"Pipeline stage failed ({type(error).__name__}). Check the run receipt.")


def _start(operation, *args):
    with spawn_environment():
        process = multiprocessing.get_context("spawn").Process(target=_child, args=(operation, *args))
        process.start()
    return process


def _finish(process):
    process.join()
    status = process.exitcode
    process.close()
    if status:
        raise RuntimeError("Pipeline stage failed")


def _schedule(items, method, cpus):
    # The analyzer and screener each measure their descendants, so neither
    # may be a descendant of the other. The supervisor only passes paths.
    parent, child = multiprocessing.get_context("spawn").Pipe()
    with child:
        fitter = _start(_fit, child, method, cpus)
    try:
        with parent:
            for index, item in enumerate(items):
                parent.send((item.prepared, item.output / "fit"))
                try:
                    if index + 1 < len(items) and items[index + 1].sensor:
                        _finish(_start(_screen, items[index + 1]))
                finally:
                    # Let both in-flight receipts close, even on screening failure.
                    parent.recv()
    finally:
        _finish(fitter)


def _phases(config, items, report, path):
    for index, item in enumerate(items):
        block = {"index": index, "input": "mapped" if item.sensor else "prepared"}
        report["acquisitions"].append(block)
        for stage in (("screen", "fit") if item.sensor else ("fit",)):
            receipt = item.output / stage / "processing.jsonl"
            if not receipt.exists() and report["status"] == "failed":
                continue
            row, = read(receipt)
            validate_row(row)
            if (any(row[key] != report[key] for key in ("experiment_id", "job_id", "commit"))
                    or row["source_dirty"]
                    or (row["status"] != "completed" and report["status"] != "failed")):
                raise ValueError("Unexpected pipeline stage receipt")
            block[stage] = row
            link(config, row["run_id"], "pipeline", path)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        super().error("Invalid pipeline arguments. See --help.")


def main(argv=None):
    parser = _Parser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, default="trf")
    parser.add_argument("--prepared", dest="inputs", action="append", nargs=1, metavar="DIR")
    parser.add_argument("--mapped", dest="inputs", action="append", nargs=2, metavar=("SENSOR", "SOURCE"))
    args = parser.parse_args(argv)
    if not args.inputs or len(args.inputs[0]) != 1:
        parser.error("Begin with a prepared acquisition")
    config = Config.load()
    config.require_allocation(scheduled=True, cuda=METHODS[args.method].requires_cuda)
    root = config.path("RESULTS_ROOT")
    destination = config.location("RESULTS_ROOT", args.output).resolve()
    if not destination.is_relative_to(root.resolve()):
        raise ValueError("Choose a fresh output directory under RESULTS_ROOT")
    output = root / destination.relative_to(root.resolve())
    items = []
    for index, values in enumerate(args.inputs):
        sensor = values[0] if len(values) == 2 else None
        if sensor is not None and sensor not in ("c4", "c5"):
            parser.error("Unknown sensor")
        source = config.location("DATA_ROOT", values[-1])
        if not (source if sensor else source / "metadata.json").exists():
            raise ValueError("Unavailable acquisition")
        items.append(Acquisition(source, output / f"{index:04d}", sensor))

    # Keep one fit pool size throughout, including the final acquisition.
    screen_cpus = int(any(item.sensor for item in items))
    fit_cpus = min(allocation(), DEFAULT_CPU_LIMIT) - screen_cpus
    if fit_cpus < 1:
        raise ValueError("Overlapping screening requires at least two allocated CPUs")
    report = dict(schema=1, status="running", method=args.method, commit=_require_revision(),
                  experiment_id=valid_id(os.getenv("RTN_EXPERIMENT_ID")),
                  job_id=valid_id(os.getenv("RTN_JOB_ID")), fit_cpus=fit_cpus, screen_cpus=screen_cpus,
                  started_utc=utc(), acquisitions=[])
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = output / "pipeline.json"
    save_json(path, report)
    start = perf_counter()
    try:
        with _trace_device(output, METHODS[args.method].requires_cuda, report):
            _schedule(items, args.method, fit_cpus)
        report["status"] = "complete"
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        report.update(elapsed_s=perf_counter() - start, finished_utc=utc())
        try:
            _phases(config, items, report, path)
        except Exception:
            report["status"] = "failed"
            raise
        finally:
            save_json(path, report)
    return report


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"Pipeline failed ({type(error).__name__}). Check the run receipts.")
