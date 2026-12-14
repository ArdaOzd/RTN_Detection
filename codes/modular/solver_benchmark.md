# RTN fitting on the C4 and C5 paper blocks

12 December 2026 · [Offline comparison](../../results/singular/solver-study-20261212/report.html) · [Measurements](../../results/singular/solver-study-20261212/summary.csv) · [Diagnostics](../../results/singular/solver-study-20261212/summary.json) · [Batch sweep](../../results/singular/solver-study-20261212/sweep.json)

[Visual residual review of 100 pixels per camera](residual_findings.md) · [Offline fit explorer](../../results/singular/reports/explorer.html)

**Use GPU trust-region reflective fitting when reproducing the CPU analysis.** Across both blocks it matched all 28,958 CPU decisions about whether a screened pixel had a multi-component fit. After refinement, only two pixels changed family. Both changed between 3G and 5G. The two solvers can still assign different parameters to weak components.

**GPU Levenberg–Marquardt (LM) is worth using for C5 prediction.** On this block its refined held-out error fell 0.063% relative to CPU. Variable projection gave nearly the same error and took longer. Fused Adam was the fastest, but its initial C5 fit changed 349 binary decisions and raised held-out error by 2.20%. Refinement reduced those 349 disagreements to one.

## Matched inputs and timing

| Camera | Acquisition | Frames | Rows and columns, zero-based | Candidates | Held-out pixels |
|---|---|---:|---|---:|---:|
| C4 | 20240328_152543 | 999 | 0–255 | 14,432 | 2,892 |
| C5 | 20241223_034059 | 10,000 | 256–511 | 14,526 | 2,853 |

The [prior study](../../results/paper_tile_results.md) supplied the ordered frame manifests, screen, clipping, medians, histogram edges, train/test counts, pixel splits and 216 controls per sensor. We checked the preparation and histogram digests, candidate indices and sensor coordinates. Every solver fit 1G, 3G and 5G to every candidate with the same weighted density objective, physical limits, starting geometries and covariance review. The center mass is the complement of the side masses in all six methods. The explicit-center variant was excluded.

The primary comparison used eight assigned CPUs or one A100 80 GB with four host CPUs. All heavy work ran in time-limited Slurm jobs. Each time below measures one complete fit process per block, including startup, compilation where applicable, input loading, covariance calculation, review and archive writes. Refined totals include both processes. Frame ingestion and histogram preparation were reused. The held-out and control jobs are separate. Single-run differences of a few seconds may reflect startup or node variation.

| Solver | C4 initial (s) | C4 both rounds (s) | C5 initial (s) | C5 both rounds (s) |
|---|---:|---:|---:|---:|
| Previous CPU | 187.41 | 219.27 | 695.37 | 733.42 |
| Previous implicit Adam | 297.45 | 418.88 | 297.78 | 511.66 |
| Optimized CPU | 162.10 | 183.63 | 691.31 | 715.67 |
| Adaptive Adam | 59.05 | 77.64 | 74.33 | 98.59 |
| Fused Adam | **8.27** | **19.12** | **8.46** | **20.69** |
| GPU trust region | 10.34 | 26.27 | 10.52 | 24.13 |
| GPU LM | 16.68 | 28.76 | 19.30 | 31.78 |
| Variable projection | 21.03 | 33.76 | 25.87 | 38.25 |

The trust-region speedups over the optimized CPU were 15.7× and 65.7× in the first round, then 7.0× and 29.7× across both rounds. LM reached 9.7× and 35.8× in the first round. These ratios apply to this workload and hardware.

### Resource use

The [runner](solver_study.py) caps workers by Slurm, CPU affinity and the cgroup quota. CPU fitting now keeps eight single-threaded workers supplied with width-sorted work, starting with longer histograms. The coordinator queues bounded tasks and merges results in candidate order. CPU utilization rose from 69.2% to 94.2% on C4 and 72.7% to 97.2% on C5. Both optimized CPU blocks used more CPU-seconds than before. The C5 wall-time reduction was only 0.6%. All 12 CPU fit archives, covering both rounds and the three cohorts, reproduced the archived arrays element for element.

A follow-up used 256-row CPU refinement batches instead of 32. It lowered full-block refinement from 21.53 to 15.04 s on C4 and 24.36 to 16.63 s on C5. The full-block fit archives matched byte for byte. Held-out arrays differed only in recomputed test errors, by at most 1.43 × 10⁻¹⁴. The Slurm wrapper now uses 256 rows for full-block CPU refinement, giving measured combined times of **177.14 and 707.94 s** when paired with the original first stage. The primary table keeps the matched 32-row experiment.

| Initial GPU method | Mean GPU activity C4 / C5 | Peak GPU activity C4 / C5 | Peak GPU memory MiB C4 / C5 |
|---|---:|---:|---:|
| Adaptive Adam | 29.3% / 30.4% | 53% / 60% | 629 / 657 |
| Fused Adam | 9.5% / 9.6% | 91% / 94% | 433 / 453 |
| Trust region | 2.9% / 2.4% | 66% / 38% | 433 / 453 |
| LM | 22.3% / 24.9% | 45% / 47% | 939 / 1,039 |
| Variable projection | 27.2% / 27.4% | 66% / 60% | 1,117 / 1,479 |

**The A100 did not stay saturated.** Device activity was sampled every 250 ms throughout the process, including startup and CPU stages. The old Adam samples used two-second intervals. The measurements can miss short kernels and do not measure occupancy. The complete GPU trust-region solver calls, including compilation and transfers, took 3.34 and 3.51 s. Most of the process time was outside those calls. Filling GPU memory would add little value for these two fixed blocks. The next performance test should keep the GPU context alive across multiple work units and overlap the remaining host work.

## What the solvers did

- [Adaptive Adam](gpu_adaptive.py) keeps the original FP32 objective, 1,200-update budget, learning rate and patience. It removes finished starts every 16 steps and preserves surviving moments. Compared with carrying every start through the same batch loop, it avoided 33.8% of C4 and 43.8% of C5 predicted histograms. It matched every previous Adam label on C4 and changed 14 on C5.
- [Fused Adam](gpu_fused_adam.py) runs the full iteration loop and analytical gradients in FP64 within one CUDA warp per start. Each start exits independently. Precision and implementation both changed, so the comparison with adaptive Adam cannot isolate either effect.
- [GPU trust region](gpu_trf.py) uses the CPU residual and analytical Jacobian, Coleman–Li scaling, reflected and constrained steps, and the same 400-evaluation limit. It solves the small shifted normal equations by Cholesky with a numerical rank safeguard. SciPy uses an augmented-Jacobian SVD. The initial prototype lost 214 C5 5G fits on nearly unobservable lobes. The corrected version brackets the final damping update and permits regularized interior steps. All families in the rerun had finite fits. One C5 5G winner exhausted the budget. The rejected prototype is kept separately under `initial-trf/`.
- [GPU LM and variable projection](gpu_lm.py) use batched FP64 derivatives and per-start damping. Variable projection solves the box-constrained linear side masses for each proposed geometry and differentiates the remaining nonlinear problem on the active face. Its median C5 5G winner used 15 evaluations versus LM's 22, but the constrained linear solves cost more per evaluation.

GPU batches held up to 2,048 histograms with a longest-to-shortest width ratio of at most 1.2. Each family needed 11 C4 and 14 C5 groups, down from 57 each, with 5.55% and 8.97% padding. Host processes scored completed batches while the coordinator submitted new work. The [frozen second round](refinement_policy_v2.json) scanned for residual and nested seeds on the CPU and regrouped only triggered GPU rows.

The [5G sweep](solver_sweep.py) timed all candidates after warm-up, excluding covariance, with caps of 512, 1,024, 2,048 and 4,096. GPU trust region and fused Adam returned identical parameters at every cap. At 2,048, trust-region solves took 0.195 and 0.241 s, and fused Adam took 0.431 and 0.633 s. Moving to 4,096 slowed C5 trust region to 0.277 s and changed fused times by under 2%. For adaptive Adam, 4,096 was fastest during the first 256 updates. That short timing probe does not establish a full-budget optimum. The scientific comparison used 2,048 throughout.

## Accuracy and limits

Changes below count individual pixels relative to the optimized CPU in the same round. Binary changes combine 3G and 5G into one RTN-candidate category. Lower weighted sum of squared errors (SSE) on the withheld frames is better.

| Refined solver | C4 family / binary changes | C4 withheld SSE | C5 family / binary changes | C5 withheld SSE |
|---|---:|---:|---:|---:|
| CPU | 0 / 0 | 89,117.877 | 0 / 0 | 112,945.438 |
| Adaptive Adam | 0 / 0 | 89,137.381 | 105 / 1 | 112,906.005 |
| Fused Adam | 0 / 0 | 89,137.359 | 106 / 1 | 112,905.822 |
| GPU trust region | 0 / 0 | 89,117.878 | 2 / 0 | 112,945.446 |
| GPU LM | 2 / 0 | 89,135.836 | 49 / 1 | **112,874.363** |
| Variable projection | 4 / 2 | **89,115.164** | 50 / 1 | 112,874.492 |

On C5 the paired 95% spatial bootstrap interval for the refined error change relative to CPU was −0.1165% to −0.0196% for LM and −0.1164% to −0.0195% for variable projection. The C4 interval for variable projection included zero. We resampled 256 spatial patches of 16 × 16 pixels with replacement 5,000 times, preserving paired scores within patches. This quantifies within-block variation. Screening, clipping and histogram grids used the full acquisition. Each selected fit was trained on the training counts at held-out coordinates. These exploratory intervals do not capture camera-to-camera variation or adjust for comparing multiple solvers.

The refined CPU and GPU trust-region totals for C5 were identical, with 3,541 1G, 8,655 3G and 2,330 5G. Two opposite changes cancel in those totals. At sensor row 321, column 257, both obtained 3G BIC 83.139. CPU's 5G scored 76.014, while GPU's 5G scored 91.102 and failed review. At row 380, column 454, 3G scored 146.531. CPU's 5G scored 159.011 and failed review, while GPU's 5G scored 88.997 and passed. Small differences in weak or coincident lobes can lead to different local solutions. Across all refined C5 5G fits, GPU trust region beat CPU by more than 1% in weighted SSE on five pixels and lost by that margin on 21.

All six refined solvers produced the same aggregate counts on the known-state controls. Each camera had 132 positives and 84 negatives. After the common screen, C4 gave 96 true positives, 49 false positives and 84 correct families among the 132 controls with a family target. C5 gave 121 true positives, 55 false positives and 109 correct families. Both Adam methods added five C5 false positives in refinement. These high false-positive counts warrant reviewing the detection rule before interpreting a selected mixture as physical RTN. CPU agreement alone cannot establish that a real pixel contains an active trap.

## Reproduction and retention

The study is under `CODES/NEW_CODES/solver-study-20261212` relative to the original cluster home. The adjacent `paper-block-20261211` workspace contains the [frozen reference inputs](../../results/paper_tile_replay.md). The local copy is [results/solver-study-20261212/](../../results/singular/solver-study-20261212/). Each `{study,refined}/<camera>/<method>/<cohort>/` contains numerical fits, metadata, process times, a job record and GPU samples where applicable. Refined runs also contain the trials. The 256-row refinement comparison is under `cpu-wide/`. The summary files and [digest manifest](../../results/singular/solver-study-20261212/manifest.json) are versioned. Large numerical archives and the generated offline report stay in the local and cluster workspaces as applicable.

Use a fresh study directory with the source packages and the same cluster runtime. The wrapper expects one Slurm task. Run CPU and GPU steps separately, with at most one GPU active. Wait for successful first-stage jobs before refinement. The commands below reproduce the primary 32-row CPU comparison. Omit the CPU refinement batch override to use the faster full-block setting.

```bash
sbatch -p cpu -c 8 --ntasks=1 --mem=8G --time=00:40:00 NEW_CODES/jobs/solver_study.sh cpu
sbatch -p gpu --gres=gpu:a100:1 -c 4 --ntasks=1 --mem=16G --time=01:20:00 NEW_CODES/jobs/solver_study.sh trf lm varpro adam fused
# After both fits complete
sbatch -p cpu -c 8 --ntasks=1 --mem=8G --time=00:20:00 --export=ALL,ROUND=refined,BATCH_SIZE=32 NEW_CODES/jobs/solver_study.sh cpu
sbatch -p gpu --gres=gpu:a100:1 -c 4 --ntasks=1 --mem=16G --time=00:40:00 --export=ALL,ROUND=refined NEW_CODES/jobs/solver_study.sh trf lm varpro adam fused
# After fitting and refinement
export REFERENCE=../paper-block-20261211
sbatch -p cpu -c 1 --time=00:12:00 --mem=5G NEW_CODES/jobs/solver_verify.sh study
sbatch -p cpu -c 1 --time=00:12:00 --mem=5G NEW_CODES/jobs/solver_verify.sh refined
sbatch -p gpu --gres=gpu:a100:1 -c 2 --time=00:12:00 --mem=12G NEW_CODES/jobs/solver_sweep.sh
# After both independent checks pass
sbatch -p cpu -c 1 --time=00:12:00 --mem=5G NEW_CODES/jobs/solver_summary.sh
# Once the summary and sweep are available
python3 -m NEW_CODES.solver_report .
```

[Independent checks](solver_metrics.py) covered 72 new runs and 24 archived references across both rounds. They reconstructed weighted and unweighted scores, BIC, review eligibility and family choices, checked covariance samples and replayed the frozen trial decisions. Both [first-round](../../results/singular/solver-study-20261212/checks/study.json) and [second-round](../../results/singular/solver-study-20261212/checks/refined.json) checks recorded zero missing or anomalous cohorts.

Source digests in each run identify the implementation. The main runner is in `355125a`, corrected trust-region solver in `9063b2d` and sparse refinement in `65d98f7`. Fused Adam used a separate source directory under `extension/` with `20b3511` and `d5a7f1f`. A temporary staging overlap meant the initial C5 adaptive Adam controls also used the runner with fused dispatch enabled. Its Adam settings, solver and scoring were unchanged. The source digests distinguish these runs. The first, rejected trust-region prototype used `1d22add`.
