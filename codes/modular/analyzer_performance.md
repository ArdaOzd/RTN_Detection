# Performance of the modular RTN analyzer

14 December 2026 · Phoebe · [User guide](analyzer.md) · [CPU measurements](../../results/modular/analyzer-20261214/cpu-check.json) · [A100 measurements](../../results/modular/analyzer-20261214/trf-check.json)

**Keep the class structure.** The initial fits, final fits and trial records for all 28,958 candidates processed by GPU trust region across the C4 and C5 paper tiles matched the pre-refactor archives byte for byte. The cleanest timing comparison was C5 on the A100. Mean pipeline time rose from 15.06 to 15.11 seconds, about 0.4%. On C4, the two composed runs averaged 14.53 seconds, 1.1% above the second direct run. The first direct C4 run was an outlier. The classes dispatch per stage and block, with no new Python objects per optimizer step or per detector pixel.

## What was measured

[The driver](jobs/benchmark_analyzer.py) started fresh Python processes under time-limited, single-task Slurm jobs. The direct arm called the pre-refactor preparation, parallel fitting and refinement functions from `ab8ec48`. The composed arm used `build_analyzer`, its logger, the same optimization budgets and the same frozen retry settings. Both arms kept the fit and refinement stages in one process. This avoids giving either side an extra interpreter or CUDA startup. It differs from the [December 12 comparison](solver_benchmark.md), which used separate processes for fitting and refinement.

- **CPU** used four allocated CPUs. Each run restored and checked the compressed raw tile, processed all 65,536 pixels, and fit a deterministic sample of 256 screened pixels per camera. C4 had 999 frames and C5 had 10,000. Initial batches held up to 32 rows, refinement batches up to 256. The first pair used separate jobs. The reverse-order pair shared a job.
- **GPU trust region** used one A100 and four host CPUs. Both arms reused the same checked screen and histogram inputs. They fit every candidate, with a cap of 2,048 rows per GPU batch and 256 rows per refinement scan. The order was direct, composed, composed, direct, with C4 before C5 in each arm. No GPU time below includes raw image preparation.

The pipeline timer includes stage I/O, fitting, review, archive writes and run logging. The process timer also covers startup, common imports and exit. It excludes queue time. Means use two observations per arm. The difference is `100 × (composed mean / direct mean − 1)`. The timings are descriptive. Two repetitions cannot establish a precise overhead or a statistically significant speedup.

| Workload | Direct runs (s) | Composed runs (s) | Mean change | Process means, direct → composed (s) |
|---|---:|---:|---:|---:|
| CPU C4 | 23.79, 22.87 | 23.31, 25.39 | +4.4% | 32.84 → 26.61 |
| CPU C5 | 133.10, 127.97 | 130.41, 128.15 | -1.0% | 132.64 → 131.47 |
| A100 TRF C4 | 37.46, 14.37 | 14.47, 14.59 | -43.9% | 31.27 → 16.46 |
| A100 TRF C5 | 15.09, 15.03 | 15.14, 15.09 | +0.4% | 16.91 → 17.01 |

The first C4 CPU process took 40.63 s, with 23.79 s inside the pipeline. Its 16.84 s outside the timer was unusually long. The cause was not isolated. On C5, the composed CPU runs spent 98.17 and 95.70 s restoring, screening and binning, about three quarters of wall time for this sampled workload. Reusing the prepared tile has a much larger effect on repeated solver comparisons than simplifying the class interface.

| Workload | CPU seconds, direct → composed | Fit and refine peak PSS, direct → composed (MiB) | Composed time outside stages (s) |
|---|---:|---:|---:|
| CPU C4 | 35.48 → 36.63 | 362.11 → 376.86 | 0.31, 0.09 |
| CPU C5 | 178.46 → 178.45 | 371.72 → 369.32 | 0.19, 0.19 |
| A100 TRF C4 | 23.16 → 23.07 | 958.17 → 966.40 | 0.07, 0.07 |
| A100 TRF C5 | 24.80 → 24.94 | 968.16 → 969.66 | 0.07, 0.07 |

CPU seconds include children. Peak proportional set size (PSS) is the sampled process-tree maximum across the two fitting stages, averaged over runs. It excludes raw preparation and can miss subsecond peaks. The JSON files also retain maximum RSS from the process timer. The time outside stages covers source hashes, package discovery, log updates, policy writes, orchestration and cleanup. It excludes the work done inside the stage functions and is not an isolated cost of Python method calls.

The first direct C4 GPU process ran for 46.30 seconds, including 37.46 seconds in the pipeline. Its next direct run took 16.23 seconds, including 14.37 in the pipeline. Only the first run in the allocation showed this delay. Startup or filesystem effects are plausible but unconfirmed. The large negative C4 mean difference therefore provides no reliable evidence of acceleration. In the four C5 processes, the initial GPU solver calls across the three families totaled 3.45–3.48 seconds per run. PyTorch's peak reserved memory was unchanged at 6 MiB for C4 and 26 MiB for C5. This allocator metric excludes CUDA context memory. No device utilization claim follows from it.

The code keeps width-sorted batches, deferred CPU covariance scoring and sparse retry batching. Plotting is lazy and was excluded from these timings. For multiple fits on the same acquisition, start from the verified preparation. The single biggest avoidable cost on the C5 raw path was redoing the screen.

## Scientific checks

[The independent checker](jobs/verify_analyzer.py) read the archives back from disk, compared SHA-256 values across all four runs per cohort and checked the raw identity and saved histograms against the frozen input. It reconstructed family scores and decisions, checked covariance samples, replayed trial selection, and verified the review and replacement rules. It did this once per byte-identical set. The archived trials include proposed starts and rejected attempts.

| Workload | Fitted | Final 1G / 3G / 5G | 3G attempts / accepted | 5G attempts / accepted |
|---|---:|---:|---:|---:|
| CPU C4 | 256 | 105 / 151 / 0 | 0 / 0 | 1 / 1 |
| CPU C5 | 256 | 76 / 147 / 33 | 6 / 1 | 9 / 9 |
| A100 TRF C4 | 14432 | 5541 / 8832 / 59 | 74 / 6 | 53 / 51 |
| A100 TRF C5 | 14526 | 3541 / 8655 / 2330 | 284 / 66 | 550 / 525 |

Both full screening outputs and both pairs of histogram archives matched the frozen paper preparations exactly. For each timed cohort, the initial fits, refined fits and trials were byte-identical across the two direct and two composed runs. The full GPU fit and trial digests also match the saved [December 12 study](solver_benchmark.md) for both cameras. These are software equivalence checks. They do not measure physical RTN detection accuracy. The smaller CPU sample also cannot establish the wall time of a full CPU refit.

## Reproducibility

The original Phoebe benchmark used three source snapshots. `baseline/` preserves the old source. `release/` contains the timed modular version. The working version is `current/`. The working version adds input validation, relative links between saved stages, extra integrity checks, NumPy histogram plotting and submission based on the configured fitter. The solver kernels, classification and retry calculations are unchanged. A replay of the C4 CPU experiment through the final launcher with eight CPUs reproduced the four-CPU run's numerical archives. A separate A100 check of the working version ran all five GPU classes on the same 16 sampled C4 candidates. It forced eligible 3G and 5G retries with `ResidualSelector(projection_margin=None)` and used 24 evaluations for least squares or 64 Adam updates. The verification read back all five run inventories, checked CUDA selection and confirmed 16 finite retry scores for each family and method. This small check measures execution coverage. Full performance timing covered CPU and GPU trust region only.

The [benchmark driver](jobs/benchmark_analyzer.sh) now loads `codes.singular` for direct runs and `codes.modular` for composed runs from the same checkout. Set `REFERENCE` to the frozen paper workspace and `RESULTS_ROOT` to a fresh directory in `.config`. Under a CPU grant run `bash codes/modular/jobs/benchmark_analyzer.sh cpu old new new2 old2`. Under a separate single-GPU grant replace `cpu` with `trf`. Each arm, method and camera has its own directory under `measurements/`. The [verifier](jobs/verify_analyzer.py) takes the measurements directory, reference directory, destination JSON and method names under a CPU allocation. The retained receipts give hashes, times, CPU costs, memory and trial counts for the original experiment.
