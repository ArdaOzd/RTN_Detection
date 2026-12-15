# FEL resource use

Experiment `01a279f3-6482-7b10-b21a-18dc0eedf75a`. The [job table](jobs.csv) and [run table](runs.csv) include the corresponding IDs, exact commits, timing, configuration and observed peaks. [Stage measurements](profiles.json) include solver families, acquisition-level settings, software versions, execution diagnostics and array hashes. [GPU traces](gpu.json) retain the device samples and trace file digests.

| Job | Wall s / limit | CPU s | Mean CPUs / grant | CPU use | PBS MiB / grant | Process RSS MiB | Processes / workers / threads | GPU mean / peak | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot-c4 | 35 / 360 | 22 | 0.63 / 1 | 62.9% | 1414 / 6144 | 236.89 | 1 / 1 / 4 | – | – |
| pilot-gpu | 7 / 240 | 11 | 1.57 / 4 | 39.3% | 721 / 6144 | 1074.14 | 5 / 3 / 13 | 6.4% / 77% | 404.0 |
| input-c5 | 433 / 960 | 233 | 0.54 / 1 | 53.8% | 10240 / 10240 | 1474.23 | 1 / 1 / 4 | – | – |
| before-c4 | 65 / 360 | 385 | 5.92 / 6 | 98.7% | 507 / 4096 | 761.57 | 8 / 6 / 12 | – | – |
| before-gpu | 134 / 540 | 187 | 1.40 / 4 | 34.9% | 1488 / 6144 | 1618.18 | 5 / 3 / 14 | 43.6% / 100% | 1436.0 |
| before-c5 | 284 / 1200 | 1684 | 5.93 / 6 | 98.8% | 524 / 4096 | 791.67 | 8 / 6 / 12 | – | – |
| intermediate-map | 37 / 420 | 126 | 3.41 / 4 | 85.1% | 588 / 10240 | 1815.72 | 1 / 4 / 6 | – | – |
| intermediate-gpu | 348 / 540 | 173 | 0.50 / 4 | 12.4% | 1365 / 6144 | 1590.94 | 5 / 3 / 14 | 17.0% / 100% | 1436.0 |
| intermediate-cpu | 347 / 1200 | 2049 | 5.90 / 6 | 98.4% | 567 / 4096 | 800.07 | 8 / 6 / 12 | – | – |
| final-gpu | 130 / 360 | 178 | 1.37 / 4 | 34.2% | 1468 / 6144 | 1661.45 | 5 / 3 / 15 | 44.3% / 100% | 1436.0 |
| final-cpu | 348 / 720 | 2065 | 5.93 / 6 | 98.9% | 562 / 4096 | 794.68 | 8 / 6 / 12 | – | – |
| final-map | 29 / 180 | 132 | 4.55 / 6 | 75.9% | 853 / 8192 | 1922.38 | 1 / 6 / 8 | – | – |
| audit-pilot | 1 / 180 | 0 | 0.00 / 1 | 0.0% | 25 / 3072 | 36.00 | 1 / 0 / 2 | – | – |
| compare | 14 / 360 | 14 | 1.00 / 1 | 100.0% | 147 / 4096 | 172.84 | 1 / 0 / 2 | – | – |
| pipeline | 143 / 540 | 209 | 1.46 / 4 | 36.5% | 1518 / 8192 | 1659.31 | 5 / 3 / 14 | 46.1% / 100% | 1502.0 |
| collection | 65 / 420 | 37 | 0.57 / 1 | 56.9% | 8192 / 8192 | 1321.62 | 1 / 1 / 2 | – | – |
| audit | 14 / 360 | 13 | 0.93 / 1 | 92.9% | 43 / 5120 | 43.18 | 1 / 0 / 2 | – | – |
| scale-gpu2 | 68 / 240 | 77 | 1.13 / 2 | 56.6% | 1135 / 6144 | 1342.94 | 3 / 1 / 12 | 37.1% / 100% | 1076.0 |
| scale-cpu2 | 189 / 420 | 376 | 1.99 / 2 | 99.5% | 285 / 4096 | 379.97 | 4 / 2 / 8 | – | – |
| scale-gpu6 | 56 / 240 | 85 | 1.52 / 6 | 25.3% | 1388 / 6144 | 1793.82 | 7 / 5 / 17 | 45.5% / 100% | 1076.0 |
| scale-cpu4 | 95 / 240 | 378 | 3.98 / 4 | 99.5% | 404 / 4096 | 579.88 | 6 / 4 / 10 | – | – |
| scale-audit | 4 / 180 | 4 | 1.00 / 1 | 100.0% | 31 / 3072 | 41.58 | 1 / 0 / 2 | – | – |

PBS recorded 2,846 s across 22 grants with 10,260 s of combined time limits. First start to last finish took 5,113 s including gaps. Queue time totaled 1 s. No study jobs ran together.

CPU time totaled 8,438 s (2.344 CPU-hours) out of 3.175 allocated CPU-hours over elapsed walltime, or 73.8%. Single-device grants occupied 0.246 GPU-hours, including the interrupted attempt.

### How to read the measurements

* Each row counts its reservation once. The process, worker and thread columns give maxima among individual run receipts. They do not add overlapping pipeline descendants or include a separate count for the supervising shell. The configured cap was one native numerical thread per worker. Helper processes, samplers and CUDA runtime threads can make observed totals larger. A zero worker count means direct verification in the parent. A dash means unavailable or inapplicable. CPU-only runs had no GPU.
* PBS memory is `resources_used.mem`. The process metric sums sampled resident set size across the tree every second, so it can count shared pages more than once or miss brief peaks. In the C5 input and collection jobs PBS reached the memory grant. The much smaller process measurements use different accounting. Leave memory headroom for file-backed data. On the optimized stages, [profiles.json](profiles.json) also records peak and time-weighted proportional set size (PSS), sample count and covered seconds at a nominal one-second cadence. Average PSS is unavailable for the baseline. Baseline stage CPU measurements can omit live children until shutdown. Use the process-tree totals from the paired timing files to compare CPU work.
* Each GPU reservation requested one RTX 4090, with 24,564 MiB visible. Device samples were taken about every 250 ms. Averages weight individual samples, including zeros, within the traces. Cold traces bracket each analyzer process. Pipeline traces include worker setup, waits and shutdown, with the two standalone controls measured separately in [runs.csv](runs.csv). Sampling does not cover every second of scheduler overhead. The interrupted trace includes the idle wait. The reported job average for the pipeline covers its six continuous traces. RAM and VRAM occupancy are sizing measurements.
* The baseline includes the measurement harness. `intermediate` covers the first implementation with a lazily populated process pool. `final` uses eager worker startup. The `mapped_after` and `top_after` keys in [inputs.json](inputs.json) refer to four workers. The `_six` suffix denotes six. The [paired summary](summary.csv) separates initial fit, refinement and the remaining startup, shutdown and bookkeeping time. Family timing includes work dispatched to host workers. GPU call time also includes host transfers. These columns overlap.
* The `intermediate-gpu` attempt was stopped after a worker failed to open a semaphore at the start of C5 Adam refinement. The last 50 seconds of device activity were zero before cancellation. PBS recorded exit 271. Final process metrics for that fit are unavailable. Its incomplete on-disk status and the scheduler-derived failure are both preserved. A cleanup warning also appeared in earlier successful jobs. The exact reason the semaphore disappeared is unresolved. The replacement run started every worker at pool creation and kept the status connection open throughout. It completed all ten GPU fits. The entire failed reservation counts toward resource totals. It contributes no time to the matched baseline or final comparison.
