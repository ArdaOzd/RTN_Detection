# CPU and GPU utilization on the C4 and C5 paper blocks

15 December 2026 · FEL OpenPBS · experiment `01a279f3-6482-7b10-b21a-18dc0eedf75a`

**Prepare each ordered input once. Use six host CPUs for independent CPU fits when available. For GPU work, keep one fitter alive for successive prepared acquisitions.** In this study the biggest gains came from avoiding repeated FITS decoding and parallelizing screening. The CPU solver was already busy. The GPU results depend on the fitter, host grant and startup cost. The numbers below are individual measured runs on a shared machine. Sub-percent changes do not establish a repeatable speedup.

## Inputs and preparation

Each acquisition uses one 256 × 256 block. C4 has 999 frames and C5 has 10,000. The original paper regions begin at (0, 0) and (256, 256) respectively. The existing first-quadrant arrays both begin at (0, 0). C4 also has a different frame order in its original acquisition map. Fitting used the same frozen paper preparation in both arms. The existing maps were compared against their own serial runs.

| Input | Candidates | First measured map read + SHA-256, s | Preparation with 1 worker, s | 4 workers, s | 6 workers, s | 1 to 6 speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 paper | 14,432 | 0.054 | 4.514 | 2.656 | 2.211 | 2.04× |
| C4 first block | 14,409 | 0.602 | 4.337 | 2.715 | 2.201 | 1.97× |
| C5 paper | 14,526 | 0.537 | 35.980 | 15.491 | 11.317 | 3.18× |
| C5 first block | 15,719 | 3.586 | 33.079 | 14.836 | 11.164 | 2.96× |

FITS decoding into the paper stack and flushing it took **20.10 s on C4 and 319.62 s on C5**. Reading the mapped payload forces every byte through SHA-256 in storage order and includes opening the file. The paper maps had just been written. No operating-system cache was flushed. Later first-block read times were about 0.053 and 0.539 s. These measurements describe reuse on this host. They cannot establish cold-storage throughput or attribute caching gains to the code. Preparation includes its normal file verification, clipping, centering, AD screening, histogramming and writing the result.

The [complete collection check](collection.json) read back the file and ordered pixel hashes of 3,242 C4 and 7 C5 stacks. That covers **214,877 frames and 28,164,774,016 bytes** in 64.86 process seconds. It reused the original conversion manifest. It did not decode all FITS again or fit every acquisition. The controlled analysis covers the two full paper blocks, all six current fitters, initial fitting and refinement. The archived explicit-center variant stays outside [TODO 1](../../../TODO.md).

## Matched fits

The cold-process timings include interpreter startup and shutdown. The last column times one invocation for two prepared inputs per fitter, including its fit-process startup, waiting and teardown. It excludes the outer pipeline interpreter startup. The cold and warm columns therefore have slightly different timing boundaries.

| Method | C4 before → final, s | C5 before → final, s | Both cold before → final, s | Both in one pipeline, s |
| --- | ---: | ---: | ---: | ---: |
| CPU | 65.46 → 65.61 | 284.13 → 283.07 | 349.59 → 348.67 | — |
| GPU trust region | 5.87 → 5.51 | 6.20 → 5.88 | 12.08 → 11.39 | 8.83 |
| Levenberg–Marquardt | 8.16 → 7.87 | 9.39 → 9.22 | 17.56 → 17.09 | 15.54 |
| Variable projection | 10.83 → 10.54 | 12.81 → 12.56 | 23.64 → 23.10 | 21.82 |
| Fused Adam | 8.09 → 7.76 | 9.94 → 9.61 | 18.03 → 17.37 | 15.79 |
| Adaptive Adam | 26.57 → 25.89 | 34.14 → 34.37 | 60.71 → 60.26 | 57.35 |

The ten cold GPU processes took **132.02 → 129.21 s** (2.1% lower). Initial fitting totaled 94.57 → 94.49 s and refinement 28.30 → 24.99 s. The remaining setup and shutdown time increased slightly. Device utilization averaged 43.62% across 533 baseline samples and 44.29% across 519 final samples. Both peaked at 100%. C4 CPU and C5 adaptive Adam were slightly slower.

Five paired pipeline calls took **119.33 s** in total, 9.6% below the cold baseline, with a 49.00% sampled GPU mean. Under the separate first-block overlap test, the C5 trust-region fit ran while one CPU prepared C4. Both fits and the C4 screen finished within 10.29 s. A standalone C4 screen can still take longer than a short fit, so schedule long preparation on a CPU queue. See [the stage receipts](pipeline.json).

## Changing the reservation

The C4 sweep used the same six fitters and the same prepared input at each grant. CPU times below are measured analyzer-process totals. Five separate cold GPU runs share each host-grant setting. [Every one of the 36 additional numerical archives matched](scale-audit.json).

| Host CPUs | CPU fit, s | CPU use | Five GPU fits, s | Host CPU use during GPU fits | Mean GPU use | GPU peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 188.43 | 99.6% | 67.13 | 56.9% | 37.1% | 100% |
| 4 | 95.54 | 99.0% | 57.57 | 34.8% | 42.5% | 100% |
| 6 | 65.61 | 98.3% | 54.55 | 25.8% | 45.5% | 100% |

Six host CPUs gave the shortest time, reducing the five-GPU-fit total by 3.02 s versus four. Four remains a reasonable shared-machine default. Two slots save host capacity when availability matters more than latency. The two-slot GPU path has one diagnostics worker and uses synchronous batch preparation. Larger grants permit one-batch lookahead. CPU fits use the allocated worker budget. No code change between reservations was necessary. The sweep covers C4 at these three grants.

## Numerical checks

* [The paired verifier](comparison.json) confirmed 12 of 12 method–camera pairs. All **36 of 36** initial, refined and trial archives matched by SHA-256, covering 3,264 array comparisons. Every archive also matched the corresponding [historical FEL run](../fel-blocks-20261214/README.md). Reconstruction checked candidate order, input and policy digests, solver settings, fit scores, decisions and refinement outcomes. All 173,748 candidate–method comparisons per stage had unchanged labels, binary outcomes and selected scores. No randomization tolerance was needed.
* All three preparation archives matched byte for byte within each ordered input across worker counts. Both FEL FITS preparations also matched the corresponding serial paper-map preparations. Against the older Phoebe preparation, the decoded stacks matched exactly. Only the AD statistic differed numerically, on 224 C4 and 122 C5 pixels, by at most 2.27 × 10⁻¹³ and 3.64 × 10⁻¹² respectively. All masks, candidate coordinates, splits and histogram values agreed. [Inputs and timings](inputs.json)
* [The full integrity inventory](audit.json) covers the input tiles, preparations, fit outputs, archived trials, traces and pilot results. It verified 81 additional pairs, including 30 warm archives, six overlap-control archives and the completed intermediate results. The seven saved C5 Adam scan chunks and the interrupted initial fit have private inventories. [The interrupted receipt](interrupted.json) records remaining metadata digests. A separate [verification pilot](audit-pilot.json) measured the first inventory. File hashes include volatile metadata. Exact equality checks cover stable numerical outputs and ordered inputs.
* [Resource report](resources.md) · [Jobs](jobs.csv) · [All measured processes](runs.csv) · [Cold pairs](summary.csv) · [Stages](profiles.json) · [GPU samples](gpu.json). No claim of 90% sustained device activity follows from occasional peaks. Time spent solving the same scientific problem and equality of the resulting arrays are the decision criteria.

## Changes to project code

| Change | Scope |
| --- | --- |
| `0849264` | Measure mapped opening and full payload scans, retain verified paper tiles and record checksums separately from preparation. |
| `f7bca5c` | Include live descendants in CPU measurements and measure stage peaks and time-weighted proportional memory on Linux. |
| `4aa5fa5` | Split deterministic AD screening and histogram work into disjoint contiguous ranges. Advance the random stream by the exact serial offset for each range. Keep unseeded and custom classifiers serial. |
| `1618fd5` | Reuse a capped spawn pool and verified read-only arrays, overlap one GPU batch preparation with the current solve, retain bounded copies of fresh refinement checkpoints and preserve deterministic output order. |
| `88c7623`, `2a108fa`, `cf1e562`, `fa9ba51` | Add file and array inventories, drift diagnostics, paired scientific reconstruction and compact receipts. Require clean pinned solver revisions and matching grants. |
| `fc756c2`, `a73ccf3` | Keep one fit process across acquisitions, budget one optional screening CPU, record continuous GPU samples across waits and reset stage memory peaks. |
| `17f1517` | Start all pool workers together before the first solve. See the [failure and retry](resources.md). |
| `9f94d05`, `ebe1862` | Document scheduling choices and handle remapped Slurm GPU indices for the Phoebe verification. The FEL numbers precede that telemetry-only change. |

No library files, solvers, objective functions, thresholds, dither seeds, component families, selection policies or convergence tolerances were changed. The timings measure combined changes. They do not isolate the effect of every individual cache or scheduling decision. [Execution details](../../../codes/modular/analyzer.md#reuse-work-across-acquisitions)

## Reproduce the comparison

The experiment ID is `01a279f3-6482-7b10-b21a-18dc0eedf75a`. Use [the processing ledger](../../processing.jsonl) for public lookup. The private FEL study directory is named `rtn-<experiment-id>` on the approved data volume. It has a separate local configuration, pinned checkouts, private command manifests and a private results root. In that root, the job UUID identifies each submitted script, and the processing index links individual receipts to their artifacts. The original acquisition maps, FITS files, ordered names and arrays remain outside Git. Keep these originals and the interrupted attempt.

* Use clean checkouts of `0849264a6784b19b8b31eeb7aa5806877302e6f8` for the baseline and `17f1517afbf070f4887994ed90b7cb9c177f1f2e` for the final measurements. The first adds measurement and retention to the existing code. The intermediate `a73ccf3f125320bf2bfa99ac8dc1540e25ba29e4` precedes eager worker startup. Its private directory is named `after`. The authoritative optimized directory is `final`.
* Configure the same `REFERENCE`, acquisition directories and runtimes. Use a new results root for each replay. Follow [processing and registration](../../../docs/processing.md) with a fresh experiment UUID, one ID per allocation, fresh run IDs and `RTN_SUBMITTED_COMMIT` from the exact executing checkout. Check live limits and the latest measurements first. Submit CPU and CUDA separately. The examples below run **inside** registered grants. Prefix each module invocation with `python3 -m codes.modular.cluster exec --allocated cpu` or replace `cpu` with `cuda` for GPU work.
* For each camera, run `scripts.benchmark_screening FITS_OUT --retain-paper --cameras CAMERA` once. The retained paper tile is `FITS_OUT/CAMERA/paper`. Run `scripts.benchmark_memmap SOURCE OUT --sensor CAMERA --workers N` for the retained tile and the corresponding first-block NPY. Use one worker on the baseline, four on the intermediate build and six on the final build. Give every output its own new directory. Use `scripts.verify_sequence_stacks CONVERSION` with the original conversion receipts for the collection check.
* On each paired revision, run `scripts.benchmark_blocks ARM/full cpu` with six CPU slots, splitting by `--cameras c4` and `--cameras c5` for the baseline. Use `scripts.benchmark_blocks ARM/full trf lm varpro fused adam` with four host CPUs and one GPU. Keep the same frozen preparation for every solver.
* For each GPU fitter, run `codes.modular.pipeline OUT --method METHOD --prepared C4_PREPARED --prepared C5_PREPARED` on the final revision. For the overlap check use `--method trf --prepared TOP_C5_PREPARED --mapped c4 TOP_C4_NPY`. Run the two controls separately with `codes.modular.main TOP_PREPARED OUT --prepared --method trf`. See [pipeline behavior](../../../codes/modular/analyzer.md#reuse-work-across-acquisitions).
* Run `scripts.verify_fel_optimization BEFORE/full FINAL/full --reference REFERENCE --commits BASE_SHA FINAL_SHA --output REPORT` using absolute input and report paths. Run `scripts.seal_study OUT` with one `--include LABEL TREE` for each inventory and `--pair LABEL LEFT RIGHT` for each pair listed in [the seal summary](audit.json). Compare raw files only for stable artifacts. Run IDs, timestamps, paths, telemetry and software revisions legitimately affect other files. The private manifests carry full file and array SHA-256 values.
* From this directory use `shasum -a 256 -c checksums.sha256` for the portable report. SHA-256 proves byte identity given trusted reference digests. It cannot regenerate missing acquisitions.
