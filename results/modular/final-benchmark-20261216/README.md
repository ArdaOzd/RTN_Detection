# Final six-fitter benchmark on FEL and Phoebe

16 December 2026 · [Offline report](report.html) · [Fits](runs.csv) · [Scheduler accounting](jobs.csv) · [Scientific checks](verification.json)

Experiment `01a27e78-e035-7660-b220-76c25519fe9f` ran clean commit `d4505b9f19e261a95349e25c83e224d3969027a3` on both hosts. Each of the 24 main timings measures one new analyzer process on one prepared block. The two extra Phoebe CPU runs check environment sensitivity. The processing ledger retains the timed-out FEL attempt and the Phoebe launcher failure, so its aggregate status reflects the timeout even though every requested fit completed on retry.

## Wall time and decisions

For these blocks, FEL GPU TRF combined the shortest wall times with exact agreement on single versus multiple components. On Phoebe, Fused Adam was fastest. For C5 on Phoebe, GPU TRF took about 1.4 seconds longer and differed from CPU on two selected families, compared with 106 for Fused Adam.

| Fitter | FEL C4 s | FEL C5 s | Phoebe C4 s | Phoebe C5 s | C4 family / binary Δ | C5 family / binary Δ |
|---|---:|---:|---:|---:|---:|---:|
| CPU trust region | 65.31 | 281.99 | 217.46 | 919.52 | 0 / 0 | 0 / 0 |
| GPU TRF | 4.92 | 5.27 | 15.13 | 15.10 | 0 / 0 | 2 / 0 |
| Levenberg–Marquardt | 7.34 | 8.63 | 22.16 | 25.27 | 2 / 0 | 49 / 1 |
| Variable projection | 10.25 | 12.03 | 27.85 | 31.99 | 4 / 2 | 50 / 1 |
| Adaptive Adam | 27.06 | 34.01 | 68.48 | 91.53 | 0 / 0 | 105 / 1 |
| Fused Adam | 7.32 | 9.52 | 12.48 | 13.71 | 0 / 0 | 106 / 1 |

Δ counts changes relative to the CPU fitter for the same camera after refinement. Family compares one, three and five components. Binary compares one against multiple components. These are agreement measures. The data do not establish which changed decision is physically correct. [Decision counts](decisions.csv) include both stages, changes in each direction and optimizer budget exhaustion.

C4 used rows and columns 0–255, 999 frames and 14,432 candidates. C5 used rows and columns 256–511, 10,000 frames and 14,526 candidates. Both used the same ordered 256 × 256 paper regions and frozen prepared inputs across both sites. The external process timer includes interpreter startup, loading prepared data, fitting, refinement, writing the run and shutdown. It excludes the parent’s preflight hash checks, raw FITS reading, initial screening, queuing and independent verification. Each cell is a single observation. Host CPU, device, interpreter and startup costs differ between systems.

## Scientific checks

All 24 main runs passed scheduled reconstruction of input and output hashes, candidate order, family scores, decision rules and refinement trials. The 72 initial, refined and trial archives match the same fitter and site in the [FEL](../fel-optimization-20261215/) and [Phoebe](../phoebe-optimization-20261215/) studies. Input identities, recipes, selection policy digests and recorded package versions also matched. Each recorded source hash was checked against the execution commit.

The [cross-site table](cross-site.csv) links the new IDs and SHA-256 values to the [earlier paired array comparison](../phoebe-optimization-20261215/cross-site.csv). Exact equality to the corresponding earlier archive on each host establishes the same cross-site results without moving the numerical arrays. Across 173,748 candidate–method entries per stage, final and BIC decisions agreed between hosts. Preliminary unweighted choices differed in 61 entries before refinement and 55 afterward. Differences between fitters are separate from differences between sites.

NumPy 2.2.6 and SciPy 1.15.3 were common to the main comparison, with PyTorch 2.7.0 for GPU fits. The [Phoebe CPU controls](cpu-controls.csv) used NumPy 2.3.3 and SciPy 1.16.2. The controls took 253.56 s on C4 and 1053.61 s on C5. All six additional archive hashes matched. The main comparison uses the versions shared with FEL and the previous study.

## Resource use

Each fit had six logical CPUs with native libraries limited to one thread per worker. CPU fits used six workers. GPU fits used five host workers and a single GPU. The process count and peak thread count are observed maxima. Process-tree RSS was sampled every second and may count shared pages more than once. [Stage data](stages.csv) include the finer memory samples. The GPU means below pool the [250 ms utilization samples](gpu-samples.csv) across each site. VRAM columns show device-wide peak and available capacity in MiB. GPU job means pool the samples across their measured fits and exclude any gaps in between. A brief peak can fall between samples.

| Main fits | N | Wall s | Fit s | Refine s | Other s | CPU s | Avg CPUs | Grant | Peak processes | Peak threads | RSS MiB | GPU mean / peak | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FEL CPU | 2 | 347.30 | 343.57 | 3.11 | 0.62 | 2058.2 | 5.93 | 98.8% | 8 | 12 | 790 | — | — |
| FEL GPU | 10 | 126.35 | 95.49 | 20.43 | 10.43 | 187.7 | 1.49 | 24.8% | 7 | 17 | 1857 | 44.7% / 100% | 1436 / 24564 |
| Phoebe CPU | 2 | 1136.98 | 1120.63 | 11.97 | 4.37 | 6511.4 | 5.73 | 95.4% | 8 | 12 | 692 | — | — |
| Phoebe GPU | 10 | 323.72 | 220.84 | 46.24 | 56.64 | 415.1 | 1.28 | 21.4% | 7 | 16 | 1921 | 21.5% / 96% | 1479 / 81920 |

FEL used one GeForce RTX 4090 and Phoebe used one A100 SXM4 80 GB per GPU job. CPU-only runs had no GPU allocation. “Other” is the remainder of process wall time. Reported fit and refinement intervals include their own loading and output work. GPU utilization covers cold processes, including host and startup work.

| All attempts | Jobs | Limit s | Job wall s | Queue s | Span s | Overlap s | CPU h used | CPU h reserved | GPU h allocated | GPU h reserved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FEL | 7 | 2580 | 744 | 0 | 1119 | 0 | 1.039 | 4.050 | 0.036 | 0.167 |
| Phoebe | 7 | 7620 | 2792 | 9 | 2200 | 968 | 4.038 | 12.500 | 0.091 | 0.300 |
| Combined | 14 | 10200 | 3536 | 9 | 2276 | 1586 | 5.076 | 16.550 | 0.126 | 0.467 |

Span runs from the first scheduler start to the last finish, including gaps. Overlap counts additional concurrent allocation time using scheduler timestamps. Summed elapsed times use scheduler accounting, which can differ slightly from start-to-finish intervals. Queue delays are summed separately. Limits, CPU-hours and GPU-hours count each job once. RAM accounting uses PBS reported memory or Slurm maximum task RSS. Missing metrics are unavailable or inapplicable.

| Site and job | Status | CPUs / GPUs | RAM MiB reserved / peak | Limit s | Wall s | Queue s | CPU s | Avg CPUs | Grant % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FEL cpu-pilot-c4 | completed | 6 / 0 | 6144 / 516.5 | 360 | 65 | 0 | 385.00 | 5.92 | 98.7 |
| FEL gpu-pilot-c4 | completed | 6 / 1 | 8192 / 857.2 | 180 | 6 | 0 | 11.00 | 1.83 | 30.6 |
| FEL cpu-c5 | timeout | 6 / 0 | 4096 / 452.1 | 240 | 260 | 0 | 1486.00 | 5.72 | 95.3 |
| FEL cpu-c5-retry | completed | 6 / 0 | 4096 / 533.0 | 1200 | 283 | 0 | 1673.00 | 5.91 | 98.5 |
| FEL gpu-remaining | completed | 6 / 1 | 8192 / 1529.8 | 420 | 123 | 0 | 177.00 | 1.44 | 24.0 |
| FEL verify-pilot | completed | 1 / 0 | 4096 / 152.6 | 120 | 1 | 0 | 1.00 | 1.00 | 100.0 |
| FEL verify-fits | completed | 1 / 0 | 2048 / 165.0 | 60 | 6 | 0 | 6.00 | 1.00 | 100.0 |
| Phoebe cpu-pilot-c4 | completed | 6 / 0 | 6144 / 599.3 | 360 | 253 | 3 | 1433.04 | 5.66 | 94.4 |
| Phoebe gpu-pilot-c4 | failed | 6 / 1 | 8192 / 0.9 | 180 | 0 | 1 | 0.00 | — | — |
| Phoebe cpu-c5 | completed | 6 / 0 | 4096 / 595.4 | 3600 | 1054 | 1 | 6152.00 | 5.84 | 97.3 |
| Phoebe gpu-pilot-retry | completed | 6 / 1 | 8192 / 1228.2 | 180 | 15 | 1 | 22.71 | 1.51 | 25.2 |
| Phoebe gpu-remaining | completed | 6 / 1 | 8192 / 1863.2 | 720 | 311 | 0 | 395.86 | 1.27 | 21.2 |
| Phoebe cpu-matched | completed | 6 / 0 | 4096 / 598.0 | 2400 | 1137 | 2 | 6513.00 | 5.73 | 95.5 |
| Phoebe verify-fits | completed | 2 / 0 | 2048 / 216.4 | 180 | 22 | 1 | 18.95 | 0.86 | 43.1 |

FEL’s first C5 CPU allocation reached its four-minute limit during fitting. PBS reported 260 seconds including termination. The completed retry used a new directory. The first Phoebe GPU launch ended before the solver started because the login interpreter was unavailable on GPU nodes. The retry used the staged interpreter from the first command. Both attempts remain in the totals. Verification was CPU-only and separate from the fit timers. The one-CPU verification request on Phoebe received two logical slots from Slurm. Accounting uses the actual grant. The [verification processes](verification-runs.csv) comprise the two-fit FEL pilot, both 12-fit checks and the two additional CPU checks on Phoebe.

## Replay

Use the [processing guide](../../../docs/processing.md) to check capacity, register each grant, export a new experiment ID and pin `RTN_SUBMITTED_COMMIT` to the clean execution checkout. Set `REFERENCE` to the restored same-site frozen preparation. Use the site-specific interpreters and package versions from the relevant receipt. The main Phoebe CPU comparison used the same staged scientific library versions as the GPU jobs. Use `cpuq` and `workq` on FEL or the CPU and GPU partitions on Phoebe. Reserve six host CPUs per fit and exactly one device for GPU work.

Run the following groups in separate CPU and GPU allocations. In these examples `python3` must resolve to the matching interpreter on the compute node. On Phoebe, use the staged Python executable and its library environment for the launcher as well as the child processes. For the matched Phoebe CPU runs, invoke `python3 -m scripts.benchmark_blocks "$DEST" cpu` directly inside that environment in a CPU allocation to preserve the staged runtime. Choose a new shared relative `DEST` under `RESULTS_ROOT`. The CPU and GPU methods occupy distinct subdirectories. These examples regroup successful invocations and exclude retries.

```sh
python3 -m codes.modular.cluster exec --allocated cpu scripts.benchmark_blocks "$DEST" cpu
python3 -m codes.modular.cluster exec --allocated cuda scripts.benchmark_blocks "$DEST" trf lm varpro adam fused
```

For an individual replay, find `run_id` in [runs.csv](runs.csv), set `RECEIPT` to the absolute `receipts/<run_id>` directory, and restore the exact prepared source including `metadata.json`. From a separate checkout at the execution commit use the [receipt replay procedure](../../README.md#replay-an-optimization-fit).

```sh
python3 -m codes.modular.main "$PREPARED" "replays/$RUN_UUID" --replay "$RECEIPT" --submit
```

For verification in a registered CPU job, use `scripts.processing_stats run` around `python3 -m scripts.compare_fel_blocks "$FIT_ROOT" --reference "$REFERENCE" --output "$REPORT"`. Set `FIT_ROOT` to the absolute grouped camera and method tree. Require both prepared blocks and all 12 intended runs to have `verified` status. Compare the three numerical digests and recorded input and recipe with the same-site historical receipt. The checksums here cover only the portable evidence. The full prepared data, fit archives, raw traces, verification reports and private index remain on their respective hosts.
