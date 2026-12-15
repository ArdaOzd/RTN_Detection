# Phoebe validation and comparison with FEL

15 December 2026 · Slurm · experiment `01a279f3-6482-7b10-b21a-18dc0eedf75a`

These are independent measurements on the original data cluster. Use the [FEL matched measurements](../fel-optimization-20261215/README.md) to estimate the benefit of the software changes. CPU models, accelerators, Python installations, shared storage, scheduler allocation and cache state differ across hosts.

## Conditions

The C4 and C5 paper blocks cover 999 and 10,000 frames. Both use the original 256 × 256 regions and ordered frame manifests. The CPU jobs restored each gzip archive into a private directory before timing the mapped read and screening. The full fits used the frozen preparation shared with FEL, covering 14,432 C4 and 14,526 C5 candidates per method. Input, solver, selection and refinement settings were held constant. The archived explicit-center variant remains outside this comparison.

The first CPU pilot used the existing Python 3.12 environment. The matched runs use Python 3.11 with NumPy 2.2.6 and SciPy 1.15.3, the same NumPy and SciPy versions as FEL. The A100 uses the project's staged runtime and PyTorch 2.7.0. No third-party library was edited. Two CPU environments can differ in performance even with identical numerical outputs. This single comparison cannot separate software effects from node, startup or cache effects.


## Timings and grant sizing

On the CPU partition, opening and hashing the full mapped payload took **0.218 s for C4 and 2.203 s for C5** with six CPUs reserved. The files had just been restored. These scans include every byte and cannot predict cold-cache disk throughput. [Input measurements](inputs.json) separate opening, hashing, preparation and validation. Restoration took 0.84 and 9.19 s. With six workers preparation took 5.47 and 23.98 s.

Using the same tiles, the automatic worker test omitted the worker-count argument and requested three CPUs. Both runs chose three workers, even though Slurm charged four slots. Preparation took 5.84 and 37.57 s. All six preparation archives agreed exactly with the corresponding six-worker outputs. The [FEL sweep](../fel-optimization-20261215/README.md#changing-the-reservation) tests all six fitters with two, four and six host CPUs.

| Method | C4 separate, s | C5 separate, s | Both separate, s | Both in one pipeline, s |
| --- | ---: | ---: | ---: | ---: |
| CPU | 194.76 | 835.20 | 1,029.96 | — |
| GPU trust region | 15.40 | 16.08 | 31.48 | 22.04 |
| Levenberg–Marquardt | 26.92 | 25.72 | 52.65 | 42.17 |
| Variable projection | 29.23 | 32.59 | 61.83 | 54.53 |
| Fused Adam | 13.63 | 14.86 | 28.49 | 21.53 |
| Adaptive Adam | 86.06 | 91.18 | 177.24 | 152.01 |

Ten GPU launches took **351.68 s** in total. Running each fitter once for two acquisitions took **292.29 s** across five [pipelines](pipeline.json). This second measure includes fit-process setup and teardown and excludes outer pipeline interpreter startup. Whole Slurm jobs took **354 → 302 s**, a 14.7% reduction including launch overhead. Sampled A100 activity rose from **19.11% to 22.73%** with a 96% peak in both jobs. One paired run per method gives limited evidence about repeatability. The A100 remained lightly used for substantial periods, despite a reduction in elapsed time.

The first C4 CPU pilot took 240.43 s. All three of its fitting archives matched the 194.76 s run in the matched environment. See the [per-method timing comparison](summary.csv) and [resource report](resources.md) for phase timings, memory, queueing, retries and all grants.

## What is identical

* **Same inputs and code changes.** The [FEL comparison](../fel-optimization-20261215/comparison.json) matched all 36 before-and-after numerical files. On Phoebe, all 30 separately launched GPU archives matched their paired-process counterparts. Both CPU refinements rerun with the original code against the exact same initial fits and policy gave the same four refined fit and trial files by SHA-256. [Replay receipts](replay.json)
* **History on Phoebe.** The [historical check](verify.json) reconstructed 15 fits including pilots and checked three preparations. It found 50 exact archive matches in 54 comparisons. The 12 primary fits account for 34 exact matches in 36 archives, including all 24 initial and refined fit files. The two remaining trial archives differ only in six seed weighted-error fields. There were 2,617 differing C4 values with maximum absolute error 1.71 × 10⁻¹³ and 4,550 C5 values with maximum 1.82 × 10⁻¹². The same C4 difference appears in the pilot. The fourth difference is the pilot preparation's AD statistic on 21,810 pixels, by at most 3.41 × 10⁻¹³. Both matched-environment preparations agreed byte for byte with history. The old-code replay reproduced the new trial files exactly, so the historical discrepancy persists independently of the optimization. Its exact source remains unknown.
* **Coverage.** The [private inventory summary](seal.json) covers 346 files, 7,276 arrays and 2,267,102,993 bytes across 11 output trees. All 45 within-study comparisons passed, including 49 byte-identical numerical archives and 3,946 array comparisons. Each full private inventory is identified by its own hash. The [pilot verification](audit-pilot.json) records the first subset. The different checks overlap and their totals should be interpreted separately.

## Across FEL and Phoebe

All 24 fitted outputs match by coordinate, candidate order, split, BIC selection and final family. Every one of **173,748 candidate–method entries** in each stage retained the same final family and binary decision. The two hosts also agree on all masks, histogram values and screen coordinates. Raw input and ordered frame-manifest hashes match.

Numerical archives cannot be interchanged byte for byte across the machines. None of the 42 archive file hashes matched. The payload, order, dtype and shape matched for 2,038 of 3,306 arrays, including 40 of 42 preparation arrays. Only the AD statistics differed in preparation. Many continuous fitted values and diagnostics also differ. [The field comparison](cross-site.csv) names every differing array. Its `decisions_aligned` column includes a preliminary choice that does differ.

The `initial_class` field uses unweighted squared error before penalization and review. Reading back the nine differing vectors, checking their payload hashes and comparing aligned entries gives the following counts. These are counts of preliminary choices, separate from the final family. Each difference also existed in the historical cross-site pair, since every corresponding fit file is byte-identical to its own site's earlier file.

| Preliminary choice | Initial fit | After refinement |
| --- | ---: | ---: |
| C4 variable projection | 15 | 4 |
| C5 CPU | 27 | 26 |
| C5 Levenberg–Marquardt | 4 | 4 |
| C5 variable projection | 15 | 16 |
| C5 fused Adam | 0 | 5 |
| All other pairs | 0 | 0 |
| Total per 173,748 | 61 (0.0351%) | 55 (0.0317%) |

One preliminary choice changed from 1 to 5 components and all other changes were between 3 and 5. The transition column reads from FEL to Phoebe with counts in parentheses. The cross-site file hashes alone cannot establish the size of every floating-point difference. Keep the original numerical files on each host for exact recovery.
## Reproduce on Phoebe

1. The private directory `optimization-<experiment-id>` is beside the original paper and solver workspaces. The private processing index there links each job UUID to its submission script, accounting, logs and process receipts. Use new IDs and a fresh output directory for each replay. Follow [the processing guide](../../../docs/processing.md). Keep the original data, manifests and all outputs, including incomplete attempts.
2. Use the [FEL replay procedure](../fel-optimization-20261215/README.md#reproduce-the-comparison) with Slurm. Use the original restored camera tiles for mapped screening, the frozen `REFERENCE` for fitting and the retained solver-study `study` and `refined` directories for verification. Pin exact SHAs from [the job records](jobs.csv) and retain the same one-device and CPU grants. The Slurm GPU nodes require the existing staged Python interpreter for the initial launcher as well as the actual analyzer. The login node interpreter path failed on the GPU node.
3. Reproduce the baseline refinement with `codes.modular.refine --prepared PREPARED --baseline INITIAL --policy POLICY --out OUT --scope all --workers 6 --batch-size 256` at `0849264`. Use the measured initial fit and policy for the matching camera. Execute the full run at `17f1517` or `ebe1862` as recorded. The latter fixes remapped GPU sampling. `7b7b58c` moves the grant check to runtime for the automatic worker-count test. Explicit six- and four-slot fitting behavior is unchanged.
4. In a verification allocation use `scripts.verify_phoebe_optimization --reference REFERENCE --archive ARCHIVE --output REPORT` at `e19eeaa`. Add one `--run LABEL CAMERA METHOD DIRECTORY` per fitted directory and `--screen LABEL CAMERA PREPARED` per preparation, all with absolute paths. The retained metadata and [December manifest](../../singular/solver-study-20261212/manifest.json) identify the original files. Use `scripts.seal_study` for inventory and archive pairs in [seal.json](seal.json). Compare the two hosts' per-array digests from their private inventories as recorded in [cross-site.csv](cross-site.csv).
5. Verify the compact evidence from this directory with `shasum -a 256 -c checksums.sha256`. [The ledger](../../processing.jsonl) groups both sites by experiment. Its status includes failed attempts even after a successful retry.
