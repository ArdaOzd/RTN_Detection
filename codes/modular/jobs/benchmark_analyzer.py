"""Compare the singular pipeline and composed analyzer in fresh allocated processes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from codes.modular.cluster import Config, allocation
from codes.modular.compare_data import read_json, save_json
from rtn.processing import public_ids
from rtn.tracking import link, track


def direct(source, output, camera, gpu, workers):
    from codes.singular import compare, compare_data, solver_study
    from codes.singular.archive_paper_tile import restore
    from codes.singular.refine import refine

    start = perf_counter()
    output.mkdir(parents=True)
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
    baseline = output / "initial"
    with compare.output_lock(baseline):
        compare.fit(prepared, "trf" if gpu else "cpu", 5, baseline,
                    workers=workers, batch_size=2048 if gpu else 32,
                    candidate_limit=None if gpu else 256,
                    execution=solver_study.ParallelFits(), backend_options={"max_nfev": 400})
    policy = Path(compare.__file__).with_name("refinement_policy_v2.json")
    refine(prepared, baseline, policy, output / "refined", scope="all", workers=workers,
           batch_size=2048 if gpu else 256)
    return start, split - start


def benchmark(source, output, camera, method, arm):
    gpu = method == "trf"
    config = Config.load()
    config.require_allocation(cuda=gpu, scheduled=True)
    workers = allocation()
    if arm == "direct":
        with track("fit-refine" if gpu else "analyze", "Compare against the composed arm on the same input.",
                   gpu=gpu, workload="Direct analyzer", method=method, camera=camera, images_read=0) as row:
            link(config, row["run_id"], "results", output)
            start, preparation = direct(source, output, camera, gpu, workers)
            wall = perf_counter() - start
            frames, height, width = read_json((source if gpu else output / "prepared") / "metadata.json")["shape"]
            row.update(frames=frames, blocks=1, pixels=height * width,
                       candidates=read_json(output / "initial/metadata.json")["candidate_count"])
    else:
        start = perf_counter()
        from codes.modular.main import build_analyzer
        analyzer = build_analyzer(method, candidate_limit=None if gpu else 256)
        if gpu:
            analyzer.run_prepared(source, output)
        else:
            analyzer.run(source, output, sensor=camera)
        row = read_json(output / "run.json")
        stages = row["stages"]
        preparation = sum(stages[key]["seconds"] for key in ("ingest", "screen") if key in stages)
        wall = perf_counter() - start
    link(config, row["run_id"], "timing", output.with_suffix(".time"))
    result = dict(**public_ids(row), arm=arm, camera=camera, method=method, wall_seconds=wall,
                  ingest_screen_seconds=preparation, remaining_seconds=wall - preparation)
    for name in ("initial", "refined"):
        meta = read_json(output / name / "metadata.json")
        result[name] = {key: meta[key] for key in ("candidate_count", "fits_sha256", "class_counts")}
        for key in ("process_tree_peak_pss_bytes", "cpu_seconds", "wall_seconds", "cuda_allocator"):
            result[name][key] = meta["resources"][key]
        if name == "refined":
            result[name]["trials_sha256"] = meta["trials_sha256"]
    save_json(output / "benchmark.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("camera", choices=("c4", "c5"))
    parser.add_argument("method", choices=("cpu", "trf"))
    parser.add_argument("arm", choices=("direct", "composed"))
    benchmark(**vars(parser.parse_args()))
