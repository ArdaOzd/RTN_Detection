# Fit specification, verification and replay

Experiment `01a28540-6c21-72c5-95f8-2cfcf4589540` · [Findings and acquisition table](README.md) · [Public receipts](accounting.csv) · [Processing ledger](../../processing.jsonl)

## Inputs

Use the [paper regions](../../paper_tile_replay.md) in the original manifest order, with the archived [FEL reference preparation and CPU fit](../fel-blocks-20261214/README.md). C4 `20240328_152543` has 999 exposures of 0.01 s, measured sensor −9.885 to −9.883 °C and cooler setpoint −10 °C. C5 `20241223_034059` has 10,000 exposures of 5 s, measured sensor −20.024 to −19.955 °C and cooler setpoint −20 °C. The matching FEL inventory checked all exposures and sampled the first and last FITS in each folder for temperatures. These jobs read verified lossless stacks and prepared counts, with zero new FITS decodes.

[Input checks](../../../codes/modular/noise_inputs.py) pin the ordered manifest, frame-first uint16 stacks, AD masks and all-frame histograms by SHA-256. The [study runner](../../../scripts/noise_study.py) verifies the archived CPU fit digests and alignment separately. Original CPU labels are used only to describe groups. The [C4](c4/all-frames.json) and [C5](c5/all-frames.json) records identify the exact inputs, previous fit, output archives and viewer bundles.

- The all-exposure arm uses the original unaltered per-pixel, median-centered 1 ADU counts. Deviations beyond ten sample standard deviations were replaced by zero after centering (78 C4 and 8,830 C5 samples). The strict dithered normal AD thresholds were 1.088 and 1.092. The all-frame mode scores the same histogram it fits. Disregard internal posterior columns in that mode. They have no predictive interpretation and the descriptive exports omit them.
- The repeatability arm preserves the original block holdout mask. It withholds the last floor(block length / 5) positions of each of five consecutive blocks in stored order. This does not assume chronological order or independent frames. The training median and training sample SD determine the center and ±10 SD replacement rule in both splits. AD uses training values alone, replacing outliers by centered zero. Counts are on an integer raw lattice translated by the exact training median. A clipped value at a half-integer training median goes to the higher of the two neighboring raw integers. The training/test replacements were 57/21 on C4 and 7,039/1,794 on C5. The common support includes test extremes, but empty training bins add zero to the likelihood and probabilities are never renormalized to the observed range.
- Both screens use row-major PCG64 seed 314159 and uniform dither in [−0.5, 0.5) ADU for AD only. The training critical values are in [C4](c4/holdout.json) and [C5](c5/holdout.json). Cross counts in order neither, training only, original only, both were 50,378 / 726 / 2,156 / 12,276 for C4 and 50,508 / 502 / 1,147 / 13,379 for C5. Higher-order repeatability fits cover the union, with the training screen used for primary comparisons. Overlap between the pilot and final inputs makes the study exploratory.

## Parameterization and objective

For a pixel with central location μ and common component SD σ, the component locations are μ and pairs μ ± dⱼ. Each side has its own mass and the center takes the balance. No mean, variance, shift or mass is estimated across pixels. For a standardized CDF F, a component at m contributes its weight times

```text
F((x + 0.5 − m)/σ) − F((x − 0.5 − m)/σ)
```

to the probability of the bin centered at x. The [scorer](../../../codes/modular/noise_scores.py) standardizes all seven kernels to unit variance. Student t uses scale √((ν−2)/ν), logistic uses √3/π, and the generalized normal uses scale √(Γ(1/β)/Γ(3/β)). Shape β = 2 gives the Gaussian. All alternatives are symmetric. Asymmetric component weights allow an asymmetric mixture.

For all shapes, the [CPU solver](../../../codes/modular/noise_fit.cpp) minimizes the negative sum of observed counts times log bin probabilities. Its damped score updates use a positive semidefinite outer-product approximation and coordinate sweeps with bounds. The experimental bounds are ±5 ADU about the pixel median, 0.75–80 ADU for σ, shifts 8–50 on C4 or 8–100 on C5, side masses 0–0.33 and sum of side masses ≤0.90. This uses the same bounds and objective for Gaussian and alternatives. The [archived solver](../../../codes/modular/common_fit.py) used center densities, observed-count weights and other bounds. The new classifications are a controlled refit.

Each larger model embeds its predecessor and tries a further empirical peak plus fixed spacing patterns. Marginal likelihood gains that clear the adjacent BIC penalty trigger reverse checks of the smaller fit by deleting each candidate pair and optimizing again. A synthetic five-peak example with displacements 33 and 65 ADU exposed the need for this check. [Regression test](../../../tests/test_noise_fit.py). The solver uses cubic Hermite interpolation of survival probabilities on 0–160 SD at steps of 1/256 and zero beyond the table. The final scores use direct distribution functions. Logarithms have a probability floor of 10⁻³⁰⁰. The training loss cannot increase by more than 10⁻⁶ nats per frame relative to the embedded predecessor. Status 0 retains a lower-order fit, a positive status gives iterations, −1 means the 240-iteration limit and −2 a stalled update. Local numerical solutions can miss better optima.

We use 2 N × training NLL per frame + p ln N, where N is that pixel's fitted frame count and p is 2, 5, 8 or 11. BIC is a selection heuristic. Zero side weights and coincident shifts create non-identifiable parameters. The shape grid is fixed and its search receives no additional penalty. BIC need not minimize TV. Separately, the empirical Bayes check uses a [Dirichlet update](https://ocw.mit.edu/courses/6-438-algorithms-for-inference-fall-2014/f4ec8e2913228f8cc644aceba43ff5e4_MIT6_438F14_Lec20.pdf) with prior concentration 4N around the same pixel's fitted masses. The predictive vector is 0.8 times the parametric fit plus 0.2 times training frequencies, with zero-base empty tails interpreted by continuity. The data-dependent prior makes this empirical Bayes. No posterior over trap counts was inferred.

## How to read the exports

- Use [C4 scores](c4/scores.csv) and [C5 scores](c5/scores.csv) for held-out results, and `descriptive.csv` in the same folders for all exposures. Fixed orders are 1, 3, 5 and 7. `bic5` and `bic7` allow any tested order up to that cap. `adaptive` chooses the lowest criterion among kernels for that pixel. `eb` applies the histogram correction after selecting the parametric fit. `prior-3G`, for example, denotes a pixel assigned 3G by the archived full-data CPU analysis. `full-reject` is the frozen screen and `train-reject` is the training-only screen.
- Each row averages per-pixel probability TV, probability SSE and NLL in nats per frame, with equal weight per pixel. The two outside-tail masses are separate bins. Deltas are test model minus the named reference. Negative deltas favor the test model. `wins` and `losses` use a 10⁻¹² tolerance on TV. The within-family rows compare allowing up to seven versus up to five. `supported-seven` requires all six sides to carry at least 1% each and adjacent shifts separated by ≥1 ADU. This diagnostic is deliberately stricter than the fitting bounds.
- `ci_low` and `ci_high` are percentile limits on paired mean TV changes from 2,000 resamples of 256 spatial blocks, seed 13671. Each block spans 16 columns and approximately 16 rows, with edges adjusted to keep interior odd/even neighboring rows together. The same blocks are used for both methods. Intervals describe spatial variation within the tile, omit between-acquisition and temporal uncertainty, and have no multiplicity correction. Very small strata do not support generalization.
- `limited` counts negative-status fits and `stable_delta` omits pixels where either fit had negative status. Across all kernel/order combinations in the final all-exposure fits, 3,799/761,824 on C4 and 8,180/763,798 on C5 hit a limit or stalled. In the repeatability fits the totals were 3,425/777,070 and 7,379/774,340. Only one selected Gaussian fit per camera among training AD rejects had negative status. Excluding flagged pairs left the C5 benefit of allowing seven at −0.0759 percentage points.
- The [independent optimizer](../../../codes/modular/noise_audit.py) checked 12 training AD rejects per camera across 12 combinations of order and shape, plus up to four additional flagged cases per combination. The mean absolute TV change from SLSQP was 0.0000072 on C4 and 0.0000038 on C5 over the random checks. Corresponding flagged means were 0.000285 and 0.000165. Two of 34 additional C5 optimizations returned non-success. The audit retains feasible improvements and leaves primary results intact. See [C4](c4/audit.json), [C5](c5/audit.json) and the separate [width check](../../../codes/modular/noise_width.py). Both sensitivity checks use seed 20261217.
- The component means in `pixel-fits.csv` are median + center offset ± shift. The peak weights and σ are the stored fitted values. The observed discrete SD in the viewer can differ from both the component SD and the underlying continuous mixture SD. The [viewer](../../../scripts/noise_viewer.py) interpolates tabulated CDFs for display and reads the saved scores directly. The large self-contained files stay outside Git.

## Resources

FEL OpenPBS `cpuq`, CPU only throughout. No GPUs requested or used, 0 GPU-hours. GPU model, utilization and VRAM are inapplicable. All queue waits were reported as zero. The jobs ran serially. The interval from first scheduled start to final completion was 25 min 41 s including gaps. Wall times below use PBS accounting, which rounds differently from process timings. Requested walltime totaled 2,760 s, actual 358 s. That is 3.85 reserved CPU-hours and 0.493 measured CPU-hours. Average use was 4.96 CPUs or 84.2% of the 2,106 CPU-seconds granted over the actual job durations.

| Job | CPUs | Limit / elapsed s | CPU s | Avg CPUs | Grant used | RAM MiB reserved / PBS peak | Job UUID |
|---|---:|---:|---:|---:|---:|---:|---|
| Pilot, 4 rows each | 3 | 300 / 4 | 5 | 1.25 | 41.7% | 4096 / 211 | `01a28549-72ad-7f9b-955a-b3ea109c9a4b` |
| Initial comparison, superseded | 6 | 900 / 111 | 519 | 4.68 | 77.9% | 4096 / 360 | `01a2854c-2d9a-7274-bbc0-d2e427a51a2f` |
| All exposures | 6 | 600 / 107 | 616 | 5.76 | 95.9% | 4096 / 411 | `01a28551-a12a-7dce-b3f4-017dbf0cefd0` |
| Final repeatability | 6 | 600 / 130 | 628 | 4.83 | 80.5% | 4096 / 367 | `01a28553-e311-7618-99fc-4cc35f0a1fba` |
| Verify C4 | 1 | 180 / 3 | 3 | 1 | 100% | 3072 / 347 | `01a2855a-dc06-76f4-8b40-6c6ce6cc936d` |
| Verify C5 | 1 | 180 / 3 | 3 | 1 | 100% | 3072 / 320 | `01a28560-e0c9-769f-9d01-af9c24b7fad0` |

Each camera ran in one analysis process. Fitting used as many worker threads as reserved CPUs, with one native library thread per worker. Verification used one worker. The sampled process tree includes compiler processes and the monitoring thread. Summed process-tree RSS can count shared pages multiple times. Its nominal one-second sampling may miss peaks. PBS memory is a separate accounting metric with unavailable sampling interval.

| Stage | Elapsed s | Verify inputs + prepare s | Fit s | Score s | CPU s | Mean CPUs / grant | Peak processes / threads | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot C4 | 1.42 | 0.11 | 0.80 | 0.18 | 2.09 | 1.48 / 49% | 1 / 3 | 65 |
| Pilot C5 | 2.27 | 0.97 | 0.86 | 0.17 | 3.04 | 1.34 / 45% | 3 / 4 | 125 |
| Initial C4 | 42.52 | 2.65 | 35.74 | 3.78 | 233.71 | 5.50 / 92% | 1 / 8 | 212 |
| Initial C5 | 68.38 | 23.22 | 41.19 | 3.61 | 285.22 | 4.17 / 70% | 1 / 8 | 1434 |
| All frames C4 | 47.29 | 0.08 | 42.72 | 3.75 | 272.03 | 5.75 / 96% | 1 / 8 | 150 |
| All frames C5 | 59.84 | 0.58 | 54.93 | 3.59 | 344.05 | 5.75 / 96% | 3 / 8 | 155 |
| Repeatability C4 | 48.93 | 2.63 | 41.84 | 3.80 | 270.26 | 5.52 / 92% | 3 / 8 | 209 |
| Repeatability C5 | 80.73 | 23.19 | 53.28 | 3.61 | 357.10 | 4.42 / 70% | 1 / 8 | 1434 |
| Audit C4 | 3.20 | — | — | — | 3.20 | 1.00 / 100% | 1 / 2 | 353 |
| Audit C5 | 2.83 | — | — | — | 2.83 | 1.00 / 100% | 1 / 2 | 353 |

Other process time includes compilation, startup and output. Camera-specific JSON receipts record build and fit archive write times. The independent verification processes combine readback, aggregation, sensitivity refits and export. Separate substage times are unavailable. No failed allocations. [Accounting](accounting.csv) also records local rendering with one worker and native thread limit one. The two viewers took 0.347 / 0.401 s and 0.289 / 0.295 CPU-s, and the two figures took 0.253 / 0.296 s and 0.248 / 0.296 CPU-s. Local CPU and RAM reservations, sampled peak threads, RAM use and scheduler limits are unavailable. Browser checks are outside the measured analysis.

## Replay

1. Follow the [processing procedure](../../../docs/processing.md). Create a fresh experiment and job IDs, a private configuration and distinct output directories. Each job requires `RTN_EXPERIMENT_ID`, `RTN_JOB_ID`, `RTN_SUBMITTED_COMMIT` and the selected checkout configuration. Use the same frozen inputs on FEL. The original paper tiles come from the retained FITS decoding in the [December 15 study](../fel-optimization-20261215/README.md). The [public job and process IDs](accounting.csv) locate the original archives in the execution site's private index.
2. The pilot used `3e6b2b8`. It covered local tile rows 126–129, six kernels and a 60-iteration ceiling. The superseded comparison at `3bfba31` added t(60) and allowed 240 iterations. The final two fit jobs used `30c845870880e8ee4f78defa1eba9bc99774a9cf` for the extra spacing start and reverse checks. Measured software was Python 3.11.2, NumPy 2.4.6, SciPy 1.17.1 and GCC 12.2.0 with C++17 and -O3. All execution revisions were clean. Full IDs are in the receipts.
3. In a CPU grant run the following for each camera with `CAMERA` equal to `c4` or `c5`. Supply the verified raw file with adjacent `frames.jsonl`, original prepared camera directory and original full refined CPU `fits.npz` from the December 14 FEL study. Use one job for both all-exposure fits, then another for the two repeatability fits.

```sh
python3 -m codes.modular.cluster exec --allocated cpu scripts.noise_study \
  "$CAMERA" "$RAW_NPY" "$PREPARED" "$CPU_FITS" --all-frames
# In the second allocation
python3 -m codes.modular.cluster exec --allocated cpu scripts.noise_study \
  "$CAMERA" "$RAW_NPY" "$PREPARED" "$CPU_FITS"
```

4. Use `0f1017b4b81b2304dbdea723e39f21f7e60089cb` for analysis and rendering. Supply the two job UUIDs under the configured result root, in the order shown. Use a fresh registered CPU job for each camera. Set `BUNDLE` to its all-frame job's camera-specific `bundle.npz`. Render privately using the corresponding original `all_hist.npz`.

```sh
python3 -m codes.modular.cluster exec --allocated cpu scripts.noise_summary \
  "$HOLDOUT_JOB" "$ALL_FRAMES_JOB" "$CAMERA"
python3 -m scripts.noise_viewer "$BUNDLE" "$PREPARED/all_hist.npz" "$VIEWER_HTML"
python3 -m scripts.plot_noise_examples "$EXAMPLES_JSON" "$FIGURE_DIR"
```

5. Compare the numeric columns and coordinates, allowing for new IDs, times and software differences. Use the camera `checks.json` files to verify exported scores and examples. The example figure metadata records the rendering run along with the source experiment and verification job. Viewers retain the original fit IDs, with separate rendering receipts in `viewer.json`. Run `shasum -a 256 -c checksums.sha256` here to check the original retained evidence.
