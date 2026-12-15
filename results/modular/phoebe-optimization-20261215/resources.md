# Phoebe resource use

Experiment `01a279f3-6482-7b10-b21a-18dc0eedf75a`. The [job table](jobs.csv) and [run table](runs.csv) include the corresponding IDs, exact commits, timing, configuration and observed peaks. [Stage measurements](profiles.json) include solver families, acquisition-level settings, software versions, execution diagnostics and array hashes. [GPU traces](gpu.json) retain the device samples and trace file digests.

| Job | Wall s / limit | CPU s | Mean CPUs / grant | CPU use | Slurm MiB / grant | Process RSS MiB | Processes / workers / threads | GPU mean / peak | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c4-cpu | 259 / 480 | 1345.245 | 5.19 / 6 | 86.6% | 704 / 8192 | 700.91 | 8 / 6 / 12 | – | – |
| pilot-gpu | 1 / 300 | 0.028 | 0.03 / 4 | 0.7% | 3 / 8192 | - | – / – / – | – | – |
| pilot-a100 | 64 / 300 | 21.737 | 0.34 / 4 | 8.5% | 1070 / 8192 | 1161.73 | 5 / 3 / 13 | – | – |
| c4-match | 204 / 480 | 1150.802 | 5.64 / 6 | 94.0% | 694 / 8192 | 676.75 | 8 / 6 / 12 | – | – |
| pilot-monitor | 17 / 300 | 22.084 | 1.30 / 4 | 32.5% | 1097 / 8192 | 1158.05 | 5 / 3 / 13 | 1.3% / 38% | 433.0 |
| c5-match | 873 / 1560 | 5035 | 5.77 / 6 | 96.1% | 2142 / 8192 | 2027.41 | 8 / 6 / 12 | – | – |
| a100-full | 354 / 1080 | 400.824 | 1.13 / 4 | 28.3% | 1708 / 8192 | 1727.02 | 5 / 3 / 14 | 19.1% / 96% | 1479.0 |
| audit-pilot | 9 / 240 | 7.257 | 0.81 / 2 | 40.3% | 187 / 4096 | 154.16 | 1 / 0 / 2 | – | – |
| a100-warm | 302 / 840 | 376.456 | 1.25 / 4 | 31.2% | 1774 / 8192 | 1719.66 | 4 / 3 / 13 | 22.7% / 96% | 1545.0 |
| auto-map | 48 / 240 | 106.747 | 2.22 / 4 | 55.6% | 1880 / 5120 | 1739.84 | 1 / 3 / 5 | – | – |
| cpu-replay | 18 / 240 | 56.429 | 3.13 / 6 | 52.2% | 555 / 4096 | 680.57 | 8 / 6 / 12 | – | – |
| verify | 31 / 480 | 24.606 | 0.79 / 2 | 39.7% | 205 / 4096 | 171.48 | 1 / 0 / 2 | – | – |
| seal | 19 / 300 | 15.339 | 0.81 / 2 | 40.4% | 37 / 4096 | 42.21 | 1 / 0 / 2 | – | – |

Slurm recorded 2,199 s across 13 grants with 6,840 s of combined time limits. First start to last finish took 1,712 s including gaps. Queue time totaled 9 s. See the overlap calculation below.

CPU time totaled 8,562.554 s (2.378 CPU-hours) out of 3.163 allocated CPU-hours over elapsed walltime, or 75.2%. Single-device grants occupied 0.205 GPU-hours, including the interrupted attempt.

From scheduler timestamps, 1,534 seconds had at least one active allocation and 665 seconds had concurrent jobs. Independent GPU fits used a separate GPU partition while the long C5 CPU job ran. A short single-CPU verification of earlier outputs also overlapped the C5 work. Combined peak reservations were 10 logical CPUs, 16 GiB RAM and one GPU across two nodes.

### Measurement details

* Each allocation appears once. Slurm charged two slots for the single-CPU verification requests and four for the three-CPU sizing test. [Jobs](jobs.csv) distinguishes requested CPU counts from accounted slots. The percentages use accounted slots. The automatically sized job consumed 2.22 CPUs on average, about 74% of the three requested. It finished in 48 of 240 s with 106.75 CPU-seconds.
* Process, worker and thread counts are the highest individual run observations or configured worker counts within a grant. Configured native numerical threads were capped at one per worker. Helper processes, telemetry and runtime threads contribute to the observed thread count. Worker count zero means the verifier ran directly. Dashes indicate unavailable or inapplicable observations. All CPU-only jobs had zero GPUs.
* Slurm reports maximum task RSS. The process metric sums process-tree RSS at one-second intervals. Shared pages may count more than once, and brief peaks may be missed. The scheduler sampling interval was unavailable. Stage profiles also retain Linux proportional memory estimates where collected.
* Each GPU grant requested one A100-SXM4-80GB with 81,920 MiB VRAM visible. Successful GPU jobs used one device. The cold and paired measurements respectively span 1,400 and 1,160 samples at approximately 250 ms intervals, including idle samples during the trace. Cold traces bracket analyzer invocations and the paired traces include fit worker startup and waits. The sampling windows exclude some scheduler and outer-launch overhead.
* Separate GPU processes spent 241.95 s in initial fits, 54.81 s in refinement and 54.92 s in other work. Paired acquisitions spent 207.24 and 55.28 s in those two stages. The remaining 29.78 s of pipeline time include 15.91 s in other per-acquisition work and 13.87 s outside the individual receipts. The CPU C4 and C5 fits spent 189.18 and 827.44 s in initial fits and 3.89 and 6.03 s in refinement. Restoration, screening, replay and verification are recorded separately in [runs.csv](runs.csv).
* Two failed pilots count in the total. `pilot-gpu` ended with exit 127 before an analyzer could launch. The requested interpreter was missing on the GPU node. Its submission revision is known but its execution revision, child metrics and device usage are unavailable. `pilot-a100` produced a valid C4 trust-region result, then the monitor failed to see the renumbered GPU. That job has no usable device trace. Switching the launcher to the staged interpreter and sampling the single visible device in `ebe1862` resolved the two failures. The next pilot and both full GPU jobs completed. All three C4 trust-region output files from each running pilot match the full run.
