# Running the modular RTN analyzer

Use [main.py](main.py) to choose the stages. [RTNAnalyzer](analyzer.py) runs them once per acquisition. The C4 and C5 notebooks, the original study commands and their saved results remain available. [Phoebe performance and parity checks](analyzer_performance.md)

## Configure a checkout

Set up the [CPU environment and private configuration](../../README.md#run-the-analyzer). All examples start at the repository root. The [configuration template](../../.config.example) accepts literal `KEY=value` lines. Quote spaces. Paths resolve from the checkout root and shell expressions do not expand. Choose a different file with `--config` or `RTN_CONFIG`.

| Settings | Purpose |
| --- | --- |
| `SCHEDULER`, `PBS_BIN`, `SLURM_BIN` | Select `pbs`, `slurm` or `local` and provide the scheduler command directory if needed. |
| `PYTHON`, `GPU_PYTHON` | CPU and optional CUDA Python executables. Install CUDA-compatible PyTorch in the GPU environment. Use `GPU_PYTHONHOME` and `GPU_SITE_PACKAGES` only for a separately staged runtime. |
| `DATA_ROOT`, `RESULTS_ROOT` | Input root and run root. Relative replay directories use the run root. Absolute arguments override either root. |
| `REFERENCE` | Frozen study workspace used by the comparison jobs. It is independent of the analyzer's input root. |
| `CPU_QUEUE`, `GPU_QUEUE` | OpenPBS queues or Slurm partitions. FEL uses `cpuq` and `workq`. |
| `CPU_CPUS`, `CPU_MEMORY`, `CPU_WALLTIME` | Single-node CPU request. The equivalent `GPU_` settings control the host portion of a one-GPU request. |

Check the current scheduler limits, running and queued jobs and node availability before submission. CPU-only jobs default to six logical CPUs and GPU jobs to four host CPUs. Both profiles honor smaller settings and cap larger settings at six. Use `--submit --cpus N` to override the count for a single job only when explicitly requested. Use a fresh output directory for each run. These examples assume a verified paper workspace under `DATA_ROOT`.

```bash
.venv/bin/python -m codes.modular.main inputs/c4 c4-cpu --sensor c4 --submit
.venv/bin/python -m codes.modular.main prepared/c5 c5-trf --prepared --method trf --submit
# Wait for the C5 run to finish before replaying it.
.venv/bin/python -m codes.modular.main prepared/c5 c5-replay --replay c5-trf --submit
```

The submitter reads the fitter and requests the matching [batch job](jobs/analyzer.sh). Scheduler output goes to `scheduler-logs/` under `RESULTS_ROOT`. Override the configured walltime with `--time HH:MM:SS`. Inside a suitable grant, omit `--submit`. In local mode CPU runs are serial outside an allocation. A CUDA fitter requires one allocated, visible GPU. Use a main guard for Python scripts that launch worker processes.

## Choose components in Python

This is a complete example for an already allocated GPU worker. Edit [build_analyzer](main.py) for the corresponding command-line defaults.

```python
from codes.modular.cluster import Config
from codes.modular.analyzer import RTNAnalyzer, Preparation
from codes.modular.anderson_darling import DitheredAD
from codes.modular.gpu_trf import GPUTrustRegion
from codes.modular.images import ImageReader
from codes.modular.run_logger import RunLogger
from codes.modular.selection import NestedSelector, RefitSelection, ResidualSelector
from codes.modular.visualization import RTNVisualizer

if __name__ == "__main__":
    analyzer = RTNAnalyzer(
        reader=ImageReader(),
        classifier=DitheredAD(dither_seed=314159, significance_level=1.0),
        preparation=Preparation(clip_scale="pixel", block_pixels=256),
        fitter=GPUTrustRegion(components=5, max_nfev=400),
        selection=RefitSelection(selectors=(
            ResidualSelector(projection_margin=0.01),
            NestedSelector(projection_margin=0.01, unexplained_fraction=0.35),
        )),
        visualizer=RTNVisualizer(normalization="counts"),
        logger=RunLogger(),
    )
    config = Config.load()
    source = config.location("DATA_ROOT", "inputs/c5")
    result = analyzer.run(source, config.location("RESULTS_ROOT", "c5-raw"), sensor="c5")
    RunLogger.verify(result.output)
    ax = analyzer.visualizer.plot_fit(result.prepared, result.final,
                                      pixel=(261, 501), coordinates="sensor")
    ax.figure.savefig(result.output / "example.png")
```

All six study fitters expose `fit(prepared, out)` and `refine(prepared, baseline, out, selection)`. Each fitter uses its own settings for both rounds. A fitter with different settings cannot accidentally refine an incompatible baseline.

| Method | Class | Main settings |
|---|---|---|
| `cpu` | [CPUTrustRegion](cpu_fit.py) | `max_nfev` |
| `trf` | [GPUTrustRegion](gpu_trf.py) | `max_nfev` |
| `lm` | [LevenbergMarquardt](gpu_lm.py) | `max_nfev` |
| `varpro` | [VariableProjection](gpu_varpro.py) | `max_nfev`, shared LM steps with separately solved side weights |
| `adam` | [AdaptiveAdam](gpu_adaptive.py) | `max_steps`, `patience`, `stop_rel`, `learning_rate`, `dtype`, `compact_every` |
| `fused` | [FusedAdam](gpu_fused_adam.py) | `max_steps`, `patience`, `stop_rel`, `learning_rate`, FP64 |

The family cap `components=5` fits 1G, 3G and 5G. Set it to 3 for 1G and 3G, or 1 to fit only 1G. The covariance review defaults to `identifiable`. `candidate_limit` selects a deterministic subset for development. The six methods share the [density model, bounds and scoring](common_fit.py). The archived explicit-center variant remains outside this study interface. A fitted mixture family alone cannot establish the number of physical RTN states.

## Inputs and stage boundaries

- **Paper tile directory.** Supply the folder with `tile.json`, `frames.jsonl` and either `raw.npy` or the retained `raw.npy.gz` with `raw-archive.json`. The reader verifies the packed and decoded digests when restoring. The preparation checks camera, geometry, raw bytes and frame order. A temporary decoded copy is released after preparation.
- **NumPy.** The reader maps C-order NPY files read-only. [First-block arrays](../../docs/sequence-stacks.md) named `*_1q1b.npy` contain `uint16` samples of shape `(256, 256, frames)` at origin `(0, 0)` on both cameras. Other numeric files default to `(frames, rows, columns)`. Use `--npy-layout frames-last` or `ImageReader(npy_layout="frames-last")` for renamed stacks. The corresponding `frames-first` setting forces the original order. Use `ImageReader(origin=(row, column))` for an offset tile. The paper C5 origin is `(256, 256)`.
- **FITS.** Pass an ordered JSON manifest such as `[["a.fits", "b.fits", "c.fits"]]`. Relative names resolve against the manifest. Use one acquisition per run to avoid mixing unrelated centering baselines. [ImageReader](images.py) reuses the camera geometry, physical FITS values, registered crops and C4 gain planes in [rtn.data](../../rtn/data.py). Default ROI is the paper tile. A custom `roi=(top, bottom, left, right)` uses zero-based, half-open active coordinates. Decode needs approximately `8 × frames × rows × columns` bytes of temporary disk.
- **Already prepared.** Call `analyzer.run_prepared(prepared, out)` for a new solver or selector comparison. This uses the saved screen and histograms as supplied. Changing the classifier or clipping requires a fresh raw run. Sharing a preparation avoids using GPU walltime for CPU-only screening.

## Reuse work across acquisitions

The submission defaults limit requests. Once a job starts, the analyzer, pipeline, mapped benchmark and solver-study refinement size their work from the effective CPU grant, including OS restrictions. For a smaller comparison set `--workers` on the mapped benchmark or standalone refinement. The mixed pipeline sets that option explicitly for the one screening CPU.

For a single acquisition, keep using `main`. The analyzer splits seeded, built-in dithered AD screening into contiguous pixel ranges within the CPU grant. Each range starts at the same position in the PCG64 stream as in the serial pass. Custom classifiers and unseeded screens stay serial. Direct calls to `compare_data.prepare` default to one worker.

The initial fit and refinement share spawned workers. The pool starts all workers together so refinement can use them after a long GPU solve. Native thread limits apply in every worker. For a CUDA fit with at least three host CPUs and multiple batches, one thread can prepare the next batch while the current one runs. Set `RTN_GPU_LOOKAHEAD=0` to disable this overlap. Batch boundaries, ordering, solver settings and selection rules stay fixed.

Decoded screen and histogram arrays have a shared 128 MiB cache for at most four archives. Every reuse checks the file hash and returns read-only views. The refinement stage still writes its checkpoints. It retains up to 64 MiB of fresh arrays per chunk group for assembly and reads older or larger checkpoints from disk.

For several acquisitions with the same fitter, [the pipeline](pipeline.py) keeps the fit process, workers and cache alive. Begin with a prepared directory. Append further `--prepared DIR` or `--mapped SENSOR SOURCE` entries in acquisition order. Use this example inside a registered, single-GPU scheduler job with the [tracking environment](../../docs/processing.md) and a clean, pinned checkout.

```bash
python3 -m codes.modular.cluster exec --allocated cuda codes.modular.pipeline \
  paired-trf --method trf --prepared prepared/c4 --prepared prepared/c5
```

For CPU fittings use `exec --allocated cpu` with `--method cpu`. A mapped entry reserves one host CPU throughout the pipeline and needs at least two allocated CPUs. Its separate process screens one acquisition ahead with CUDA hidden. The supervisor passes paths and waits for both active stages before advancing. When preparation takes longer than fitting, preparing the inputs in a CPU job first avoids holding an idle GPU.

Each numbered subdirectory contains a `fit` run and, for mapped inputs, a `screen` run. The supervisor gets its own run UUID and a top-level `processing.jsonl` receipt. Its process-tree totals include the child stages, which can overlap. Count the supervisor once for the whole invocation and use the child receipts for stage details. The CUDA trace includes waits between acquisitions.

Use `pipeline.json`'s `elapsed_s` for [matched throughput comparisons](../../docs/processing.md#recheck-an-optimization-study). It covers dispatch, worker startup, fitting, waiting, teardown and trace collection. The supervisor receipt also times validation and report assembly. Both intervals exclude startup of the outer Python interpreter.

## Classifiers, selection and plots

Screening consumes clipped, median-centered traces. [DitheredAD](anderson_darling.py) adds uniform dither for the normality test only. Its PCG64 stream starts afresh for each tile in row-column-frame order, independent of block size. The threshold is a percentage significance level, so 1.0 means 1%. The histogram retains undithered samples. To replace the screen, implement [Classifier](compare_data.py) with a name and a `start(n_frames)` method. Its tile state gets one read-only pixel-by-frame block at a time, returns a score and boolean decision per pixel, and reports JSON settings via `metadata()`. [Example alternative](../../tests/test_classifier.py)

[ResidualSelector](residual_selector.py) checks proposed starts from residual peaks against the incumbent. [NestedSelector](nested_selector.py) tests the two possible 3G projections of a stored 5G fit. Selection runs in batches. Only triggered rows are optimized, and every trial is retained. The next family can use the best objective even when covariance review keeps a different fit. Remove a selector from the tuple to disable it, or use `RefitSelection(selectors=())` to skip refinement. The analyzer skips inapplicable strategies and empty screens. [Example custom selector](../../tests/test_selection.py)

Use the visualizer independently at any time. It returns Matplotlib axes and imports plotting code only on demand. The following calls are independent examples.

```python
view = RTNVisualizer()
view.plot_image("frame.fits", camera="c5", roi=(256, 512, 256, 512))
view.plot_trace("raw.npy", pixel=(5, 245), origin=(0, 0))
view.plot_trace("example_1q1b.npy", pixel=(5, 245))
view.plot_screen(result.prepared, field="candidate_mask")
view.plot_histogram(result.prepared, pixel=(5, 245))
view.plot_fit(result.prepared, result.initial, pixel=(5, 245), family=3)
view.plot_fit(result.prepared, result.final, pixel=(261, 501), coordinates="sensor")
view.plot_binned(counts, edges, params=parameters, family=5)
```

A two-dimensional array, a frame-first stack, an NPY path, an open `ImageStack`, or a decoded FITS image works for the image view. For a renamed sequence, pass `ImageReader(npy_layout="frames-last").read_npy(path)` to the visualizer. For an archived stack, use `reader.read(source, sensor, scratch_directory)` and plot the returned stack before closing the temporary directory. The histogram and fit views accept packed archives, directories, or in-memory mappings. A legacy fit dictionary or decoded JSONL record needs the original fitted trace. The default fit overlay uses the recorded training split and maps a fitted subset back to its candidate rows. Coordinates are always row first.

The example below uses two neighboring pixels from the saved C5 trust-region refinement. Each panel contains 10,000 observations. The line labeled 5G is the sum of the five dashed curves.

![Observed C5 histograms, fitted densities and individual Gaussian components at rows 261 and 262 of column 501](../../results/modular/analyzer-20261214/c5-overlay.png)

## Reconstructing a run

[RunLogger](run_logger.py) atomically updates `run.json` on stage entry and exit. It records settings, Git revision and source change status when available, input and source hashes, package versions, allocation, timing, candidate counts, class counts, trial diagnostics and an artifact inventory. Failure records identify the stage and exception type without copying exception text. The run deliberately omits external input locations and account details. Retain the original ordered source and code version.

- `prepared/` contains the screen maps, all-pixel and candidate histograms, split masks and preparation metadata for a raw run.
- `initial/` contains the first fit archive, numerical diagnostics, covariance, selection and resource metadata.
- `policy.json` stores the applied strategy settings. `refined/` adds the second fit archive, scanned rows, decision flags, proposed starts, trial scores and acceptance masks.
- `result.final` points to the refined directory when one exists and to the initial directory otherwise.

`RunLogger.verify(out)` reads back and hashes the local outputs. Add `prepared=source` to check external preparation metadata and both reused input archives. `RTNAnalyzer.replay(previous, source, fresh_out)` reconstructs built-in settings, checks input identity, reruns the stages, and compares the SHA-256 of every numerical archive. It can rebuild from a complete run record even if large outputs were moved. For a custom screen or selector, provide the trusted implementation classes in `classifier_types` or `selector_types`. Replay never imports code named by an untrusted JSON recipe. Changed math libraries, compression or hardware can yield different bytes. Such a replay is marked failed and leaves its outputs available for diagnosis.
