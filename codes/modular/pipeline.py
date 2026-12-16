"""Fit ordered acquisitions in one allocation, screening at most one ahead.

Start with --prepared DIR, followed by any number of --mapped SENSOR NPY or
--prepared DIR arguments. A mapped source may also be a restored paper tile.
As in main, input paths use DATA_ROOT and the fresh output uses RESULTS_ROOT.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter

from rtn.process_usage import GPU_SAMPLE_MS, finish_gpu_trace, gpu_receipt, monitor_gpu
from rtn.processing import public_ids, read, revision, utc, valid_id, validate_row
from rtn.runtime import configure_native_environment, spawn_environment
from rtn.tracking import link, require_submitted_revision, track

if __name__ == "__main__":
    configure_native_environment()

from .archive_cache import reuse_prepared
from .cluster import Config, JobParser, allocation, limit_allocation
from .compare_data import save_json
from .main import build_analyzer
from .solver_study import METHODS
from .worker_pool import reuse_fit_pool


@contextmanager
def _trace_device(config, output, scheduler, row, report):
    """Cover startup, waits between acquisitions and shutdown, including idle samples."""
    if not METHODS[row["method"]].requires_cuda:
        row["gpus_used"] = 0
        yield
        return
    trace = output / "gpu.csv"
    report["gpu_trace_status"] = "incomplete"
    monitor = monitor_gpu(trace, verified_scheduler=scheduler)
    finished = False
    try:
        link(config, row["run_id"], "gpu", trace)
        yield
        finished = True
    finally:
        try:
            summary = finish_gpu_trace(monitor, trace)
            metrics = gpu_receipt(trace, summary)
            validate_row({**row, **metrics})
        except Exception:
            # A second failure in telemetry must not hide a stage failure.
            if finished:
                row["end_reason"] = "gpu-trace-failed"
                raise
        else:
            row.update(metrics)
            report["gpu"] = {**summary, "sample_ms": GPU_SAMPLE_MS}
            report["gpu_trace_status"] = "complete"


@dataclass(frozen=True)
class Acquisition:
    source: Path
    output: Path
    sensor: str | None

    @property
    def prepared(self):
        return self.output / "screen" / "prepared" if self.sensor else self.source


def _fit(channel, method, cpus):
    with channel, limit_allocation(cpus), reuse_fit_pool(), reuse_prepared():
        analyzer = build_analyzer(method)
        while True:
            try:
                prepared, output = channel.recv()
            except EOFError:
                return
            require_submitted_revision(revision())
            analyzer.run_prepared(prepared, output)
            channel.send(True)


def _screen(item):
    # This process owns its environment. Use the same interpreter and native
    # dependencies as the fit without opening a second CUDA context.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from .mapped_screening import screen

    screen(item.source, item.sensor, item.output / "screen", workers=1)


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


def main(argv=None):
    parser = JobParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, default="trf")
    parser.add_argument("--prepared", dest="inputs", action="append", nargs=1, metavar="DIR")
    parser.add_argument("--mapped", dest="inputs", action="append", nargs=2, metavar=("SENSOR", "SOURCE"))
    args = parser.parse_args(argv)
    if not args.inputs or len(args.inputs[0]) != 1:
        parser.error("Begin with a prepared acquisition")
    config = Config.load()
    scheduler = config.require_allocation(scheduled=True, cuda=METHODS[args.method].requires_cuda)
    output = config.result_path(args.output)
    # All stages must belong to the same registered allocation.
    valid_id(os.getenv("RTN_EXPERIMENT_ID"))
    valid_id(os.getenv("RTN_JOB_ID"))
    items = []
    for index, values in enumerate(args.inputs):
        sensor = values[0] if len(values) == 2 else None
        if sensor is not None and sensor not in ("c4", "c5"):
            parser.error("Unknown sensor")
        source = config.location("DATA_ROOT", values[-1])
        items.append(Acquisition(source, output / f"{index:04d}", sensor))

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    mapped = sum(item.sensor is not None for item in items)
    with track("pipeline", "Inclusive process tree with setup and reporting. GPU traces span all stages when available. "
               "Do not add screen or fit rows.",
               config=config, output=output, method=args.method,
               workload=f"{len(items)} acquisitions, {mapped} mapped") as row:
        return _supervise(config, output, scheduler, items, row)


def _supervise(config, output, scheduler, items, row):
    report = dict(schema=1, status="running", method=row["method"], **public_ids(row),
                  commit=row.get("commit"), source_dirty=row.get("source_dirty"),
                  started_utc=utc(), acquisitions=[])
    path = output / "pipeline.json"
    link(config, row["run_id"], "pipeline", path)
    try:
        require_submitted_revision(row)
        for item in items:
            if not (item.source if item.sensor else item.source / "metadata.json").exists():
                raise ValueError("Unavailable acquisition")
        # Keep one fit pool size throughout, including the final acquisition.
        screen_cpus = int(any(item.sensor for item in items))
        fit_cpus = allocation() - screen_cpus
        if fit_cpus < 1:
            raise ValueError("Overlapping screening requires at least two allocated CPUs")
        report.update(fit_cpus=fit_cpus, screen_cpus=screen_cpus)
        save_json(path, report)
        # Preserve the throughput interval separately from the whole supervisor receipt.
        start = perf_counter()
        try:
            with _trace_device(config, output, scheduler, row, report):
                _schedule(items, row["method"], fit_cpus)
        finally:
            report["elapsed_s"] = perf_counter() - start
        report["status"] = "complete"
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        report["finished_utc"] = utc()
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
