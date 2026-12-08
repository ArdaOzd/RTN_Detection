# FEL CPU benchmark for 1,000 C4 and 1,000 C5 frames

Measured on 2026-12-08 from `b03859f` on `speed-refactor`. The run used FEL's AMD Ryzen 7 9700X and CPU-only PBS job 17878 in `cpuq`. PBS reserved four logical CPUs and 8 GiB of RAM on a single node. The four granted CPUs were SMT siblings across two physical cores. The run stayed inside that affinity mask and limited native numerical-library threading to one per process. A four-thread budget permits one coordinator and up to three fit workers.

## Workload

Both camera notebooks set `ROI = PAPER_ROI[CAMERA]`. `python -m rtn c4` and `python -m rtn c5` run their shared analysis code with the corresponding camera geometry and fitting settings, and write numerical archives. The benchmark used these entry points and omits Jupyter rendering and diagnostic plots. Both modes processed 65,536 spatial pixels and 65,536,000 pixel samples, using retained scratch on FEL's `/mnt/data` Btrfs filesystem, a 64 MiB processing block target, and seed `341203`. Both runs fit every eligible candidate. The same allocation ran C4 followed by C5.

| Input | C4 | C5 |
| --- | ---: | ---: |
| Distinct individual FITS frames | 1,000 | 1,000 |
| Frames available in selected acquisition | 1,018 | 10,000 |
| Original dimensions, width × height | 4,160 × 4,096 | 11,664 × 8,750 |
| Stored first-quadrant dimensions | 2,048 × 2,048 | 5,832 × 4,375 |
| Analysis rows and columns, zero-based half-open | `[0, 256)`, `[0, 256)` in active image | `[256, 512)`, `[256, 512)` in source HDU 1 |
| FITS file sizes summed over the input set | 2,752,747,200 B | 15,113,537,280 B |
| Exposure time in FITS headers | 0.1 s | 5 s |

Both data sets use `RICE_1` row-tiled compression. The reader decodes the tiles needed for the analysis section. The file-size totals count the complete input files. Actual disk reads depend on the requested tiles and filesystem caching. Each input manifest takes the first 1,000 timestamped individual frames in filename order from one acquisition. C5 uses the historical notebook's acquisition. The C4 notebook's historical acquisition had 999 frames at 0.01 s. The selected C4 acquisition is in the same camera subtree, matches the geometry, readout code, and compression, and has the closest exposure among matching sequences with at least 1,000 timestamped frames. All input headers were checked for consistent geometry, exposure, compression, and readout within each selection.

## Measured performance

| Measure | C4 | C5 |
| --- | ---: | ---: |
| Wall time | 88.03 s | 145.30 s |
| Throughput | 11.36 frames/s | 6.88 frames/s |
| CPU time, user + system | 229.47 CPU-s | 347.04 CPU-s |
| User CPU time | 228.41 s | 345.35 s |
| System CPU time | 1.06 s | 1.69 s |
| CPU usage, one fully busy CPU = 100% | 260.7% | 238.9% |
| Average utilization of four-CPU grant | 65.2% | 59.7% |
| Peak sampled CPU usage, logical CPUs | 3.03 | 3.02 |
| Peak process-tree PSS | 767.0 MiB | 772.1 MiB |
| Largest individual process peak RSS | 652.8 MiB | 649.2 MiB |
| FITS read and preprocessing | 12.68 s | 31.47 s |
| Anderson–Darling screen | 1.51 s | 1.54 s |
| Fit and review | 72.96 s | 110.50 s |
| Remaining wall time, mainly startup and archive output | 0.88 s | 1.79 s |
| Fit workers used | 3 | 3 |
| AD-eligible candidates and share of ROI | 14,496 (22.12%) | 9,112 (13.90%) |
| Final models | 1G 12,523, 3G 1,973 | 1G 7,230, 3G 1,750, 5G 132 |
| Infeasible 5G optimizer starts | 0 | 4 |
| Pixels changed by covariance review per round | 11,652, 49, 20, 4 | 7,821, 3,174, 86, 62, 33, 26, 16, 14, 7 |
| Retained trace scratch reserved | 500.0 MiB | 500.0 MiB |
| Verified result ZIP size | 11.45 MiB | 9.93 MiB |

Timing starts when the headless Python subprocess launches and ends when it is reaped. This includes import time, scratch processing, fitting, and writing and syncing the result ZIP. Input-header validation, the 64-frame pilot for each camera, PBS scheduling, and final archive readback are outside the timed interval. Header checks and pilots may warm filesystem caches. There was one timed run per camera, with no cache flush. C4 and C5 use different sensor data, ROI coordinates, and fit settings. Treat the results as throughput for these workloads. Wall time is rounded from a polling clock with up to 0.25 s of reap delay.

C5 took 1.65× as long as C4 in this job. Fitting and review accounted for 82.9% of C4 wall time and 76.1% of C5 wall time. Every candidate received a final model. The concurrent FEL inventory scan was suspended throughout both timed runs. The finished PBS job recorded 5 min 16 s of wall time, 9 min 56 s of CPU time, and 6,424,332 KiB for both its memory and virtual-memory counters. These job-level counters include validation, pilots, coordination, and archive checks.

The allocation used Python 3.11.2, Astropy 8.0.3, NumPy 2.4.6, and SciPy 1.17.1. The Linux process accounting includes child processes waited on by the application. Peak process-tree RAM is summed proportional resident memory (PSS), sampled from `/proc/*/smaps_rollup` every 0.25 s. PSS apportions shared pages, including shared trace maps. It can miss brief peaks and excludes unmapped page-cache pages. The monitor retained the peak PSS. Average RAM usage is unavailable. The separate maximum RSS is Linux's high-water RSS for the largest individual process. CPU usage is `100 × CPU seconds / wall seconds`, so four fully busy CPUs would be 400%. The utilization column uses the full four-CPU grant as 100%.

## Verification

Each published ZIP passed its CRC check. The archives report 1,000 frames in one acquisition group, 256 × 256 finite AD and RMS maps, the expected seed, and an ordered manifest fingerprint that matches the actual input list. The set of fit-record coordinates matches the recalculated AD candidate set exactly. Final model counts match the verified fit records.

- C4 ordered relative frame list SHA-256 `c367e4840a4f6418c3fa697faa5a49bd4c53d47874c2cbd4142faa7f1c7470c6`.
- C5 ordered relative frame list SHA-256 `32b7ce64112ca1642fdb14074e3f7454e721f95c05a1b5140ddcdc3c82b201f4`.

The private FEL run directory under `/mnt/data/$USER/rtn-fel-bench.LIWesL` contains the manifests, measurement runner, and result archives. The runner invokes `python -m rtn {c4,c5} --manifest <camera-manifest> --storage retained --max-threads 4 --candidate-limit 0 --seed 341203 --scratch <scratch> --output <new-archive>` once per camera. The [CPU analysis guide](rtn-cpu-analysis.md#batch-execution) describes the command and controls. The [earlier performance audit](rtn-performance-report.md) measured synthetic inputs locally. This single-grant benchmark measured the current implementation on real frames. Measuring FEL worker scaling or speedup over the historical code requires timed runs at other worker counts or against the earlier implementation.
