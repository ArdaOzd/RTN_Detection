# FEL resource accounting · 14 December 2026

The two solver jobs requested **58 minutes** of walltime and ran for **6 min 51 s**. All ten jobs together requested **2 h 13 min** and recorded **14 min 36 s** of job runtime. The first job started 25 min 44 s before PBS recorded the last completion. This span includes gaps, waits and overlapping work.

[Benchmark results](README.md) · [Sanitized PBS records](pbs.csv) · [Per-process measurements](summary.csv) · [GPU replay](replay.json)

## Solver processes

The CPU run used the Ryzen 7 9700X. The GPU run used one RTX 4090. Each method and camera pair ran in a separate analyzer process, sequentially within each job. Each fitting pool had one native numerical thread per worker. The recorded pool size is a concurrency limit. Peak live OS thread counts were not sampled.

| Job | Analyzer processes | Worker configuration | Avg busy CPUs / slots | CPU utilization | GPU utilization, mean / peak | Peak sampled process-tree RAM | Peak device VRAM |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| CPU solvers | 2 | Coordinator and up to 8 fit workers | 7.87 / 8 | 98.4% | N/A | 633 MiB | N/A |
| GPU solvers | 10 | GPU coordinator and up to 3 host workers | 1.32 / 4 | 33.0% | 42.0% / 100% | 1,495 MiB | 1,436 MiB |

GPU utilization covers 550 samples at 250 ms intervals during the ten analyzer processes, including startup. The independent replay averaged 7.4% over 55 samples, peaked at 94% and used up to 424 MiB. PBS reserved a whole GPU with 24,564 MiB visible. It specified no separate VRAM quota. The sampling covers analyzer processes, excluding the CUDA preflight. Peaks between samples may be missed.

## Job accounting

Times are minutes and seconds. Requested walltime is a maximum. Actual time uses the completed PBS walltime field. CPU utilization is recorded CPU seconds divided by elapsed seconds and reserved CPU slots. PBS records whole seconds, so very short jobs have limited precision. A dash indicates missing resolution.

| Stage | CPUs | GPUs | CPU time | Avg busy CPUs | CPU % | RAM requested (GiB) | PBS memory (MiB) | Wall limit | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU environment | 1 | 0 | 0:07 | 0.78 | 77.8 | 3 | 715 | 7:00 | 0:09 |
| GPU package install | 1 | 0 | 0:32 | 0.49 | 49.2 | 4 | 4,096 | 20:00 | 1:05 |
| CPU solvers | 8 | 0 | 35:10 | 7.87 | 98.4 | 6 | 666 | 36:00 | 4:28 |
| Locate acquisitions | 1 | 0 | 0:00 | <1 | — | 2 | 43 | 4:00 | 0:01 |
| GPU checks and solvers | 4 | 1 | 3:09 | 1.32 | 33.0 | 10 | 1,798 | 22:00 | 2:23 |
| C4 read and screening | 1 | 0 | 0:14 | 0.47 | 46.7 | 5 | 2,033 | 14:00 | 0:30 |
| Independent fit verification | 1 | 0 | 0:06 | 1.00 | 100.0 | 4 | 156 | 10:00 | 0:06 |
| C5 read and screening | 1 | 0 | 2:40 | 0.47 | 47.1 | 5 | 5,120 | 14:00 | 5:40 |
| GPU replay | 4 | 1 | 0:23 | 1.64 | 41.1 | 5 | 740 | 3:00 | 0:14 |
| Array comparison | 1 | 0 | 0:00 | — | — | 2 | 82 | 3:00 | 0:00 |

Both screening jobs saved measurements and exited with status 1 when the checksums differed from the old compressed files. The follow-up array comparison passed. The [screening notes](README.md#verification) quantify the AD differences. Both attempts are included in the totals.

### Interpreting totals

- All ten jobs consumed 2,541 CPU-seconds out of 3,223 allocated CPU-slot seconds, or 78.8%. The requested maximum was 27,600 CPU-slot seconds. The GPU jobs occupied the device for a combined 2 min 37 s against 25 min requested.
- The acquisition lookup overlapped GPU startup, and GPU replay overlapped C5 ingestion. The walltime sum counts each job separately. PBS submission-to-start intervals total 6 min 05 s, including dependency holds. They overlap other jobs and cannot be added directly to elapsed time.
- PBS memory is the scheduler's reported job-level metric. Process-tree RAM is sampled proportional set size (PSS) during fitting and refinement, apportioned across shared pages. The two measurements have different scope. The C5 screening job reached its 5 GiB accounting limit. Allow additional headroom on a repeat.
- The [per-process CSV](summary.csv) gives CPU seconds, worker budget, process runtime, sampled PSS, GPU activity and device memory for each solver and camera. The two solver jobs include additional overhead and CUDA checks. Auxiliary job process and thread counts were not captured.
