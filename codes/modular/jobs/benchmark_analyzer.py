"""Run one arm of the analyzer comparison inside a fresh Slurm process.

Set PYTHONPATH to the source root under test. Run this file by path so the
same driver can measure the parent revision and the composed analyzer.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from codes.modular import compare, compare_data, solver_study
from codes.modular.archive_paper_tile import restore
from codes.modular.refine import refine


def direct(source, output, camera, gpu):
    if gpu:
        prepared = source
    else:
        prepared = output / "prepared"
        with TemporaryDirectory(dir=output) as temp:
            raw = Path(temp) / "raw.npy"
            restore(source, raw)
            compare_data.prepare(raw, camera, prepared, frame_manifest=source / "frames.jsonl",
                                 source_metadata=source / "tile.json")
    split = perf_counter()
    workers = solver_study.allocation()
    baseline = output / "initial"
    with compare.output_lock(baseline):
        compare.fit(prepared, "trf" if gpu else "cpu", 5, baseline,
                    workers=workers, batch_size=2048 if gpu else 32,
                    candidate_limit=None if gpu else 256,
                    execution=solver_study.ParallelFits(), backend_options={"max_nfev": 400})
    policy = Path(compare.__file__).with_name("refinement_policy_v2.json")
    refine(prepared, baseline, policy, output / "refined", scope="all", workers=workers,
           batch_size=2048 if gpu else 256)
    return split


def benchmark(source, output, camera, method, arm):
    gpu = method == "trf"
    solver_study.allocation()
    start = perf_counter()
    if arm == "direct":
        output.mkdir(parents=True)
        split = direct(source, output, camera, gpu)
        preparation = split - start
    else:
        from codes.modular.main import build_analyzer
        analyzer = build_analyzer(method, candidate_limit=None if gpu else 256)
        if gpu:
            analyzer.run_prepared(source, output)
        else:
            analyzer.run(source, output, sensor=camera)
        stages = compare_data.read_json(output / "run.json")["stages"]
        preparation = sum(stages[key]["seconds"] for key in ("ingest", "screen") if key in stages)
    wall = perf_counter() - start
    result = dict(arm=arm, camera=camera, method=method, wall_seconds=wall,
                  ingest_screen_seconds=preparation, remaining_seconds=wall - preparation)
    for name in ("initial", "refined"):
        meta = compare_data.read_json(output / name / "metadata.json")
        result[name] = {key: meta[key] for key in ("candidate_count", "fits_sha256", "class_counts")}
        for key in ("process_tree_peak_pss_bytes", "cpu_seconds", "wall_seconds", "cuda_allocator"):
            result[name][key] = meta["resources"][key]
        if name == "refined":
            result[name]["trials_sha256"] = meta["trials_sha256"]
    compare_data.save_json(output / "benchmark.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("camera", choices=("c4", "c5"))
    parser.add_argument("method", choices=("cpu", "trf"))
    parser.add_argument("arm", choices=("direct", "composed"))
    benchmark(**vars(parser.parse_args()))
