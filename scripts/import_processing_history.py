"""Yield the RTN processing history recoverable from compact benchmark evidence."""

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMERAS = {"c4": 999, "c5": 10_000}
PIXELS = 256 * 256
FEL_BLOCKS = "results/modular/fel-blocks-20261214"
PHOEBE_ANALYZER = "results/modular/analyzer-20261214"
PHOEBE_STUDY = "results/singular/solver-study-20261212"
PAPER_TILES = "results/singular"
RTX_4090 = "NVIDIA GeForce RTX 4090"
A100 = "NVIDIA A100-SXM4-80GB"


def _json(path):
    return json.loads((ROOT / path).read_text())


def _csv(path):
    with (ROOT / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _row(experiment, site, evidence, *, suffix=None, kind="experiment", stage="benchmark",
         status="completed", end_reason="verified", **fields):
    key = f"{experiment}-{suffix}" if suffix else experiment
    return dict(key=key, experiment=experiment, site=site, evidence=evidence, kind=kind,
                stage=stage, status=status, end_reason=end_reason, **fields)


def _cpu(elapsed, cpu_seconds, cpus=None):
    fields = {"elapsed_s": elapsed, "cpu_s": cpu_seconds}
    if elapsed > 0:
        fields["avg_cpus"] = cpu_seconds / elapsed
        if cpus:
            fields["cpu_pct"] = 100 * fields["avg_cpus"] / cpus
    if cpus:
        fields["cpus"] = cpus
    return fields


def _gpu(model, average, peak, peak_memory, memory, sample_ms):
    return dict(gpus=1, gpus_used=1, gpu_model=model, gpu_avg_pct=average,
                gpu_peak_pct=peak, peak_vram_mib=peak_memory, vram_mib=memory,
                gpu_sample_ms=sample_ms)


def _fel_blocks():
    key = "fel-blocks-20261214"
    date = "2026-12-14"
    evidence = f"{FEL_BLOCKS}/pbs.csv"
    summary_path = f"{FEL_BLOCKS}/summary.csv"
    records = _csv(summary_path)
    yield _row(key, "fel", f"{FEL_BLOCKS}/resources.md", date=date,
               note="Six solvers used the same prepared camera tiles and ran sequentially within each solver job.")

    stages = {
        "setup": ("setup", "CPU environment setup consumed one logical CPU."),
        "ginstall": ("install", "GPU package installation ran in the CPU queue."),
        "cpu": ("fit-refine", "Two analyzer processes ran in sequence with up to eight fit workers each."),
        "find": ("locate", "Acquisition lookup was a separate short CPU job."),
        "gpu": ("fit-refine", "Ten analyzer processes ran in sequence after the CUDA preflight."),
        "screen": ("screen", "C4 completed read and preparation. A later check accepted AD roundoff after the checksum failure."),
        "verify": ("verify", "Independent verification read the solver output."),
        "screenb": ("screen", "C5 reached its RAM grant. A later check accepted AD roundoff after the checksum failure."),
        "replay": ("replay", "Two trust-region processes reproduced the archived numerical results."),
        "check": ("compare", "The follow-up array comparison passed with the documented AD tolerance."),
    }
    replay_path = f"{FEL_BLOCKS}/replay.json"
    replays = _json(replay_path)
    for job in sorted(_csv(evidence), key=lambda item: int(item["finished_offset_s"])):
        name = job["stage"]
        stage, note = stages[name]
        job_key = f"job-{name}"
        exit_code = int(job["exit_status"])
        fields = dict(date=date, scheduler="pbs", reserved_s=int(job["requested_wall_s"]),
                      elapsed_s=int(job["elapsed_wall_s"]), queue_s=int(job["wait_s"]),
                      cpu_s=int(job["cpu_time_s"]), cpus=int(job["allocated_cpu_slots"]),
                      ram_mib=1024 * int(job["requested_ram_gib"]),
                      peak_ram_mib=float(job["pbs_mem_mib"]), ram_metric="pbs-mem",
                      gpus=int(job["allocated_gpus"]), exit_code=exit_code)
        if job["avg_busy_cpus"]:
            fields.update(avg_cpus=float(job["avg_busy_cpus"]), cpu_pct=float(job["cpu_grant_pct"]))
        if name in {"screen", "screenb"}:
            camera = "c4" if name == "screen" else "c5"
            source = _json(f"{FEL_BLOCKS}/{camera}/screening.json")
            frames, height, width = source["shape"]
            fields.update(camera=camera, frames=frames, images_read=frames, pixels=height * width,
                          blocks=1, candidates=source["candidate_count"], input_s=source["fits_seconds"],
                          prepare_s=source["preparation_seconds"])
        elif name == "cpu":
            fields.update(processes=2, workers=8, threads_per_worker=1)
        elif name == "gpu":
            gpu_runs = [row for row in records if row["method"] != "cpu"]
            count = sum(int(row["samples"]) for row in gpu_runs)
            avg = sum(float(row["gpu_mean_pct"]) * int(row["samples"]) for row in gpu_runs) / count
            fields.update(_gpu(RTX_4090, avg, max(float(row["gpu_peak_pct"]) for row in gpu_runs),
                               max(float(row["gpu_peak_mib"]) for row in gpu_runs), 24_564, 250))
            fields.update(processes=10, workers=3, threads_per_worker=1)
        elif name == "replay":
            gpu_runs = [value["gpu"] for value in replays.values()]
            avg = sum(row["mean_pct"] * row["samples"] for row in gpu_runs) / sum(row["samples"] for row in gpu_runs)
            fields.update(_gpu(RTX_4090, avg, max(row["peak_pct"] for row in gpu_runs),
                               max(row["peak_memory_mib"] for row in gpu_runs), 24_564, 250))
            fields.update(processes=2)
        allocation = _row(key, "fel", evidence, suffix=job_key, kind="job", stage=stage, note=note,
                   status="failed" if exit_code else "completed",
                   end_reason="checksum-mismatch" if exit_code else "job-exited", **fields)

        if name in {"cpu", "gpu"}:
            for run in sorted(records, key=lambda r: _json(
                    f"{FEL_BLOCKS}/{r['camera']}/{r['method']}/run.json")["finished_utc"]):
                camera, method = run["camera"], run["method"]
                is_gpu = method != "cpu"
                if is_gpu != (name == "gpu"):
                    continue
                run_path = f"{FEL_BLOCKS}/{camera}/{method}"
                receipt = _json(f"{run_path}/run.json")
                timing = _json(f"{run_path}/timing.json")
                fields = _cpu(timing["seconds"], timing["cpu_seconds"], int(run["host_cpus"]))
                fields.update(gpus=0, workers=3 if is_gpu else 8, threads_per_worker=1)
                if is_gpu:
                    gpu = timing["gpu"]
                    fields.update(_gpu(gpu["model"], gpu["mean_pct"], gpu["peak_pct"],
                                       gpu["peak_memory_mib"], 24_564, 250))
                yield _row(key, "fel", summary_path, suffix=f"{camera}-{method}", kind="run", date=date,
                           stage=stage, note="The process reused prepared histograms and included startup and writes.",
                           job=f"{key}-{job_key}", scheduler="pbs", camera=camera, method=method, cohort="full",
                           frames=int(run["frames"]), images_read=0, pixels=PIXELS, blocks=1,
                           candidates=int(run["candidates"]), processes=1, exit_code=timing["exit_code"],
                           peak_ram_mib=float(run["peak_pss_mib"]), ram_metric="fit-refine-pss",
                           fit_s=float(run["initial_s"]), refine_s=float(run["refine_s"]),
                           commit=receipt["revision"]["commit"], source_dirty=receipt["revision"]["source_changes"],
                           started_utc=receipt["started_utc"], finished_utc=receipt["finished_utc"],
                           workload="Prepared paper tile", **fields)
        elif name == "replay":
            for camera, measurement in replays.items():
                gpu = measurement["gpu"]
                yield _row(key, "fel", replay_path, suffix=f"replay-{camera}", kind="run", date=date,
                           replay=f"{key}-{camera}-trf",
                           stage=stage, note="Independent GPU trust-region replay of the prepared paper tile.",
                           job=f"{key}-{job_key}", scheduler="pbs", camera=camera, method="trf", cohort="full",
                           frames=CAMERAS[camera], images_read=0, pixels=PIXELS, blocks=1, processes=1,
                           candidates=14_432 if camera == "c4" else 14_526, cpus=4,
                           elapsed_s=measurement["seconds"], workload="Prepared paper tile replay",
                           **_gpu(gpu["model"], gpu["mean_pct"], gpu["peak_pct"], gpu["peak_memory_mib"], 24_564, 250))
        yield allocation


def _fel_early_cpu():
    key = "fel-cpu-20261208"
    date = "2026-12-08"
    report = "docs/rtn-fel-cpu-benchmark.md"
    samples_path = "docs/rtn-fel-pss-samples.json"
    revision = "b03859f0712c578f39f1411d72e18efaa17977bd"
    yield _row(key, "fel", report, date=date, commit=revision,
               note="Each allocation measured a real C4 and C5 tile with 1,000 FITS frames per camera.")
    initial = {
        "c4": dict(elapsed_s=88.03, cpu_s=229.47, peak_ram_mib=767.0),
        "c5": dict(elapsed_s=145.30, cpu_s=347.04, peak_ram_mib=772.1),
    }
    repeat = {
        camera: dict(elapsed_s=row["wall_seconds"], cpu_s=row["cpu_seconds"],
                     peak_ram_mib=row["tree_pss_kib"] / 1024)
        for camera, row in _json(samples_path)["measurements"].items()
    }
    initial_job = dict(**_cpu(316, 596, 4), peak_ram_mib=6_424_332 / 1024, ram_metric="pbs-mem")
    for batch, runs, evidence, accounting in (
        ("initial", initial, report, initial_job), ("repeat", repeat, samples_path, {"cpus": 4}),
    ):
        yield _row(key, "fel", report, suffix=f"job-{batch}", kind="job", date=date, stage="analyze",
                   note="One PBS allocation ran both camera processes and their preflight pilots.",
                   end_reason="verified-results", scheduler="pbs", ram_mib=8192, gpus=0, **accounting)
        for camera, timing in runs.items():
            yield _row(key, "fel", evidence, suffix=f"{batch}-{camera}", kind="run", date=date, stage="analyze",
                       note="The headless analysis includes FITS reads, screening, fitting and verified archive output.",
                       job=f"{key}-job-{batch}", scheduler="pbs", camera=camera, method="cpu", cohort="full",
                       frames=1000, images_read=1000, pixels=PIXELS, blocks=1, processes=1,
                       candidates=14_496 if camera == "c4" else 9_112, workers=3, threads_per_worker=1,
                       ram_metric="process-tree-pss", peak_ram_mib=timing["peak_ram_mib"], gpus=0,
                       workload="FITS paper region", commit=revision,
                       **_cpu(timing["elapsed_s"], timing["cpu_s"], 4))


def _phoebe_analyzer():
    key = "phoebe-analyzer-20261214"
    date = "2026-12-14"
    report = "codes/modular/analyzer_performance.md"
    yield _row(key, "phoebe", report, date=date,
               note="Direct and composed analyzers were timed twice per method with byte-identical numerical outputs.")
    for method, groups in (("cpu", (("old",), ("new",), ("new2", "old2"))),
                           ("trf", (("old", "new", "new2", "old2"),))):
        evidence = f"{PHOEBE_ANALYZER}/{method}-check.json"
        measurements = _json(evidence)
        gpu = method == "trf"
        for arms in groups:
            job = f"job-{method}-{'-'.join(arms)}"
            yield _row(key, "phoebe", report, suffix=job, kind="job", date=date, stage="analyze",
                       status="unknown", end_reason="accounting-unavailable", scheduler="slurm", cpus=4, gpus=int(gpu),
                       note="The grouped process measurements survived the allocation accounting.")
            for arm in arms:
                for camera in measurements:
                    measured = camera["runs"][arm]
                    direct = arm in {"old", "old2"}
                    fields = {"gpu_model": A100, "gpus_used": 1} if gpu else {}
                    if direct:
                        fields["component_commit"] = "ab8ec48ab62b674b8d0a7df3ba8c19b36da121b7"
                    note = ("Prepared histograms were reused for every screened pixel."
                            if gpu else "The cached raw tile was prepared before fitting 256 selected pixels.")
                    if arm == "old" and camera["camera"] == "c4":
                        note += " This was the first process and showed unusually long startup or pipeline time."
                    yield _row(key, "phoebe", evidence, suffix=f"{method}-{arm}-{camera['camera']}", kind="run",
                               date=date, stage="fit-refine" if gpu else "analyze", note=note, job=f"{key}-{job}",
                               scheduler="slurm", camera=camera["camera"], method=method, cohort="full",
                               frames=camera["frames"], images_read=0, pixels=PIXELS, blocks=1,
                               candidates=camera["fitted"], processes=1, gpus=int(gpu),
                               peak_ram_mib=measured["fit_refine_peak_pss_bytes"] / 2**20, ram_metric="fit-refine-pss",
                               workload="Direct analyzer" if direct else "Composed analyzer",
                               **_cpu(measured["process_s"], measured["process_cpu_s"], 4), **fields)


def _archived_bytes(base, path, descriptor):
    """Use local metadata only when it matches the tracked archive receipt."""
    target = ROOT / base / path
    if not target.is_file():
        return None
    content = target.read_bytes()
    if len(content) != descriptor["bytes"] or hashlib.sha256(content).hexdigest() != descriptor["sha256"]:
        raise ValueError("Archived metadata failed verification")
    return content


def _archived_process(base, receipts, sample_ms, *, cpus=None):
    content = {name: _archived_bytes(base, receipt["path"], receipt) for name, receipt in receipts.items()}
    if content["process-time.json"] is None or content["metadata.json"] is None:
        return None
    time = json.loads(content["process-time.json"])
    metadata = json.loads(content["metadata.json"])
    execution = metadata.get("execution", {})
    reserved_cpus = execution.get("slurm_cpus") or cpus
    metrics = _cpu(time["wall_seconds"], time["user_seconds"] + time["system_seconds"], reserved_cpus)
    metrics.update(candidates=metadata["candidate_count"], exit_code=time["exit_code"], processes=1)
    workers = execution.get("pool_size", metadata.get("workers"))
    if workers is not None:
        metrics["workers"] = workers
    peak = metadata.get("resources", {}).get("process_tree_peak_pss_bytes")
    if peak:
        metrics.update(peak_ram_mib=peak / 2**20, ram_metric="process-tree-pss")
    if nvidia_csv := content.get("nvidia-smi.csv"):
        samples = list(csv.DictReader(nvidia_csv.decode().splitlines(), skipinitialspace=True))
        busy = [float(row["utilization.gpu [%]"]) for row in samples]
        devices = {row["name"] for row in samples}
        capacity = {int(row["memory.total [MiB]"]) for row in samples}
        if len(devices) != 1 or len(capacity) != 1 or not all(0 <= value <= 100 for value in busy):
            raise ValueError("Invalid archived GPU telemetry")
        metrics.update(_gpu(devices.pop(), sum(busy) / len(busy), max(busy),
                            max(int(row["memory.used [MiB]"]) for row in samples), capacity.pop(), sample_ms))
        metrics["date"] = datetime.strptime(samples[0]["timestamp"][:10], "%Y/%m/%d").date().isoformat()
        if not reserved_cpus:
            metrics.pop("gpus")
    elif metadata["backend"] == "cpu":
        metrics["gpus"] = 0
    return metrics, content.get("slurm-job-id")


def _phoebe_study():
    key = "phoebe-solver-study-20261212"
    date = "2026-12-12"
    evidence = f"{PHOEBE_STUDY}/manifest.json"
    summary_path = f"{PHOEBE_STUDY}/summary.json"
    manifest = _json(evidence)["artifacts"]
    summary = _json(summary_path)["runs"]
    summary_rows = {
        ("study" if row["round"] == 1 else "refined", row["camera"], row["method"], "full"): row
        for row in summary
    }
    archive_folders = dict.fromkeys(path.removesuffix("/process-time.json")
                                    for path in manifest if path.endswith("/process-time.json"))
    stages = {
        "study": ("fit", "Initial fit on the prepared paper-tile cohort."),
        "refined": ("refine", "Second-round fit reused the matching initial archive."),
        "cpu-wide": ("refine", "The CPU follow-up increased the refinement batch to 256 rows."),
        "initial-trf": ("fit", "The early trust-region prototype was superseded after numerical review."),
    }
    yield _row(key, "phoebe", "codes/modular/solver_benchmark.md", date=date,
               note="Six matched solvers used prepared full, held-out and synthetic-control cohorts on both cameras.")
    jobs = {}
    runs = []
    for folder in archive_folders:
        group, camera, method, cohort = folder.split("/")
        stage, note = stages[group]
        receipts = {name: dict(manifest[path], path=path) for name in (
            "process-time.json", "metadata.json", "nvidia-smi.csv", "slurm-job-id",
        ) if (path := f"{folder}/{name}") in manifest}
        archived = _archived_process(PHOEBE_STUDY, receipts, 250)
        origin = evidence
        if archived is not None:
            metrics, job_id = archived
        elif published := summary_rows.get((group, camera, method, cohort)):
            origin = summary_path
            job_id = None
            metrics = {"elapsed_s": published["seconds"], "cpus": published["host_cpus"],
                       "cpu_pct": published["cpu_pct"], "candidates": published["n"],
                       "peak_ram_mib": published["peak_pss_mib"], "ram_metric": "process-tree-pss",
                       "processes": 1, "gpus": int(method != "cpu")}
            if method != "cpu":
                metrics.update(gpu_model=A100, gpus_used=1, gpu_avg_pct=published["gpu_pct"],
                               gpu_peak_pct=published["gpu_peak_pct"], peak_vram_mib=published["gpu_peak_mib"],
                               gpu_sample_ms=250)
        else:
            continue
        metrics.setdefault("date", date)
        if job_id:
            if job_id not in jobs:
                job = _row(key, "phoebe", evidence, suffix=f"job-{group}-{camera}-{method}-{cohort}", kind="job",
                           stage="solve", date=metrics["date"], scheduler="slurm", status="unknown",
                           end_reason="accounting-unavailable", cpus=metrics["cpus"], gpus=int(method != "cpu"),
                           note="The archive groups these processes by their recorded Slurm allocation.")
                jobs[job_id] = job
            metrics["job"] = jobs[job_id]["key"]
        if archived:
            metrics["threads_per_worker"] = 1
        completed = metrics.get("exit_code", 0) == 0
        runs.append(_row(key, "phoebe", origin, suffix=folder.replace("/", "-"), kind="run", stage=stage,
                         status="completed" if completed else "failed", end_reason="verified" if completed else "process-exited",
                         note=note, scheduler="slurm", camera=camera, method=method, cohort=cohort,
                         frames=CAMERAS[camera], images_read=0, pixels=216 if cohort == "controls" else PIXELS, blocks=1,
                         workload="Synthetic controls" if cohort == "controls" else "Prepared paper tile", **metrics))
    yield from jobs.values()
    yield from runs


def _phoebe_batch_sweep():
    key = "phoebe-batch-sweep-20261212"
    evidence = f"{PHOEBE_STUDY}/sweep.json"
    record = _json(evidence)
    date = "2026-12-12"
    yield _row(key, "phoebe", evidence, date=date,
               note="The solver-only sweep changed the maximum batch size for three GPU solvers.")
    for arm in record["measurements"]:
        camera, method, cap = arm["sensor"], arm["method"], arm["cap"]
        yield _row(key, "phoebe", evidence, suffix=f"{camera}-{method}-{cap}", kind="run", date=date,
                   stage="batch-sweep", end_reason="measurement-recorded", camera=camera, method=method, cohort="full",
                   frames=CAMERAS[camera], images_read=0, pixels=PIXELS, blocks=1, candidates=arm["candidate_count"],
                   elapsed_s=arm["wall_seconds"], gpus_used=1, gpu_model=record["device"],
                   workload=f"5G solver batch cap {cap}",
                   note="This arm measures the solver calls for one model family within the larger sweep.")


def _phoebe_paper_tiles():
    key = "phoebe-paper-tiles-20261211"
    evidence = f"{PAPER_TILES}/result-manifest.json"
    report = "results/paper_tile_results.md"
    manifest = _json(evidence)
    date = manifest["experiment_date"]
    yield _row(key, "phoebe", report, date=date,
               note="Original CPU and Adam solvers used the same prepared paper tiles and frozen refinement policy.")

    published = {
        "c4": {"cpu": (187.41, 31.86), "gpu_codes": (297.45, 121.43), "gpu_codes_w0": (401.98, 154.50)},
        "c5": {"cpu": (695.37, 38.05), "gpu_codes": (297.78, 213.88), "gpu_codes_w0": (392.43, 440.49)},
    }
    for camera, data in manifest["cameras"].items():
        for scope, methods in data["fit_archives"].items():
            cohort, round_name = scope.split("_")
            round_index = int(round_name[1:]) - 1
            stage = ("fit", "refine")[round_index]
            for method, files in methods.items():
                cpu = method == "cpu"
                receipts = {name: files[name] for name in ("process-time.json", "metadata.json", "nvidia-smi.csv")
                            if name in files}
                cpus = (8 if cpu else 4) if cohort == "full" else None
                archived = _archived_process(PAPER_TILES, receipts, 2000, cpus=cpus)
                origin = evidence
                if archived is not None:
                    metrics, _ = archived
                elif cohort == "full":
                    origin = report
                    metrics = dict(elapsed_s=published[camera][method][round_index], cpus=cpus,
                                   candidates=data["screened_candidates"], processes=1, gpus=int(not cpu))
                    if not cpu:
                        metrics.update(gpus_used=1, gpu_model=A100)
                else:
                    continue
                completed = metrics.get("exit_code", 0) == 0
                metrics.setdefault("date", date)
                yield _row(key, "phoebe", origin, suffix=f"{camera}-{method.replace('_', '-')}-{cohort}-{round_name}",
                           kind="run", stage=stage, status="completed" if completed else "failed",
                           end_reason="verified" if completed else "process-exited", scheduler="slurm", camera=camera,
                           method=method.replace("_", "-"), cohort=cohort, frames=CAMERAS[camera], images_read=0,
                           pixels=216 if cohort == "controls" else PIXELS, blocks=1, note="Archived original solver process on the prepared cohort.",
                           workload="Synthetic controls" if cohort == "controls" else "Prepared paper tile", **metrics)


def history():
    """Yield experiments and their scheduler jobs and timed processes in deterministic order."""
    yield from _fel_early_cpu()
    yield from _phoebe_paper_tiles()
    yield from _phoebe_study()
    yield from _phoebe_batch_sweep()
    yield from _phoebe_analyzer()
    yield from _fel_blocks()
