# How much does a Gaussian miss in a single pixel?

17 December 2026 · [C4 examples](c4/c4-examples.png) · [C5 examples](c5/c5-examples.png) · [Settings and replay](replay.md) · [Resource accounting](accounting.csv)

## Recommendations

**Keep the Gaussian noise assumption for ordinary pixels on both cameras.** It is an appropriate approximation for these acquisitions. Among pixels where Anderson–Darling did not reject normality, the Gaussian had the lowest mean held-out total variation of the seven single-component shapes on both cameras. This supports using the model without assuming every pixel is exactly Gaussian.

**Include a seven-component Gaussian mixture (7G) among the candidate models for C5.** Choose between 1G, 3G, 5G and 7G separately for each pixel. Of the 1,063 C5 pixels that selected 7G, 897 improved on separate exposures compared with allowing up to 5G. C4 selected 7G only twice, so the evidence supports retaining its existing component limit.

No single alternative distribution consistently reduced residuals on both cameras. A Student t with 30 degrees of freedom helped some of the hardest C5 pixels.

Every fit belongs to one pixel. The center, width, displacements and weights all come from that pixel's own histogram. The two offline viewers contain the all-exposure results, including the individual peak centers in raw ADU. The repeatability calculation fits each pixel again with part of its sequence and asks whether the residual advantage survives on other exposures of **that same pixel**.

## Start with one pixel

C5 row **428**, column **311** used to be classified as 5G. The discrepancy is summarized below as total variation (TV), half the sum of absolute differences between observed and fitted bin probabilities including both outside tails. A TV of 6% means that 6% of the probability mass would need to move to reproduce the histogram. Smaller values are better.

| Fit at (428, 311) | Central location, raw ADU | Component SD, ADU | TV on all 10,000 frames | TV on the 2,000 withheld frames |
|---|---:|---:|---:|---:|
| 5 Gaussian | 512.978 | 4.734 | 18.72% | 20.32% |
| 7 Gaussian | 512.804 | 3.774 | 7.86% | 10.03% |
| 7 Student t(30) | 512.737 | 3.719 | **6.24%** | **8.77%** |

The first two numeric columns describe the all-exposure fit. Each held-out prediction uses a separate fit. This pixel had the largest training BIC improvement from allowing seven Gaussians on C5, so it illustrates a large effect. The adjacent paper examples also show the variation between pixels. C5 (256, 396) has a fitted 3G central peak at 512.417 ADU with component SD 3.462 ADU. Its neighbor (256, 397) has a 1G mean of 512.658 ADU and SD 3.102 ADU.

[Individual C4 parameters](c4/pixel-fits.csv) · [Individual C5 parameters](c5/pixel-fits.csv). The tables cover the four examples per camera, including every fitted alternative. Each viewer covers all 65,536 coordinates in its block.

![C5 test histograms, predictions and signed residual counts](c5/c5-examples.png)

## Which pixels and frames?

We used the original ordered 256 × 256 regions of the [paper](https://arxiv.org/abs/2505.24540), verified by stack, manifest, histogram and screen SHA-256. Coordinates are zero-based sensor rows and columns. Exposure coverage spans both entire sequences. The FEL acquisition inventory sampled the first and last FITS in each folder for temperature. Those two readings do not bound the intermediate frames.

| Camera | Image folder | Exposure | Measured sensor | Cooler setpoint | Frames | Rows and columns |
|---|---|---:|---:|---:|---:|---|
| C4 | `20240328_152543` | 0.01 s | −9.885 to −9.883 °C | −10 °C | 999 | 0–255 |
| C5 | `20241223_034059` | 5 s | −20.024 to −19.955 °C | −20 °C | 10,000 | 256–511 |

Anderson–Darling (AD) rejects a single normal distribution above the 1% cutoff. A non-rejection is compatible with a Gaussian and cannot prove that the pixel is free of RTN. We fit one component everywhere and up to seven on the rejects. The reproducible full-data screen gave 14,432 C4 and 14,526 C5 rejects. The [historical paper count](../../../docs/conference-paper-provenance.md) for C5 is 14,530. The previous labels below come from the frozen refined CPU analysis of these coordinates.

### All exposures, individual fits

Each cell is mean per-pixel TV in percent. Compare within each row. C4 has roughly one tenth as many frames per pixel, so its empirical bin counts fluctuate more. Both blocks represent single acquisitions. Camera, exposure, temperature and sample size change together.

| Pixels | Count | Components fitted | Gaussian | Student t(30) | Student t(60) | Per-pixel shape choice |
|---|---:|---:|---:|---:|---:|---:|
| C4 AD non-rejects | 51,104 | 1 | 5.928 | 5.926 | 5.903 | 5.798 |
| C5 AD non-rejects | 51,010 | 1 | 1.610 | 1.858 | 1.667 | 1.601 |
| C4 previously 1G | 5,541 | 1 | 7.700 | 7.038 | 7.312 | 6.579 |
| C4 previously 3G | 8,832 | 3 | 6.685 | 6.663 | 6.667 | 6.556 |
| C4 previously 5G | 59 | 5 | 8.276 | 8.223 | 8.252 | 8.064 |
| C5 previously 1G | 3,541 | 1 | 2.550 | 2.164 | 2.185 | 2.338 |
| C5 previously 3G | 8,655 | 3 | 2.062 | 2.082 | 2.033 | 1.979 |
| C5 previously 5G | 2,330 | 5 | 3.576 | 3.337 | 3.432 | 3.050 |

Shape choice minimizes the training likelihood criterion across seven fixed kernels. It can favor a different model than TV. These figures describe the data used to choose and fit the curve. Allowing extra components or more choices can absorb sampling fluctuations.

For the previously 5G C5 pixels, fixing the order at five gave Student t(30) a repeatable advantage over Gaussian in **1,470 of 2,330** cases. Mean held-out TV went from 6.370% to 6.203%. The change was −0.168 percentage points (spatial interval −0.199 to −0.141). With seven components the gap narrowed to 5.910% versus 5.880%. This group was defined with all exposures and is descriptive. It suggests that heavier tails can compensate for some unresolved structure.

### Component counts from all exposures

For each pixel, the lowest Bayesian information criterion (BIC) selects an order within each shape. Zero-weight or overlapping peaks can occur. The counts describe selected models. They cannot establish the number of physical states.

| AD rejects | Shape | 1 | 3 | 5 | 7 |
|---|---|---:|---:|---:|---:|
| C4 | Gaussian | 3,380 | 10,918 | 131 | 3 |
| C4 | Student t(30) | 6,042 | 8,315 | 72 | 3 |
| C4 | Student t(60) | 4,918 | 9,413 | 98 | 3 |
| C4 | Per-pixel shape | 8,845 | 5,561 | 26 | 0 |
| C5 | Gaussian | 2,375 | 8,775 | 2,222 | 1,154 |
| C5 | Student t(30) | 3,657 | 8,114 | 1,783 | 972 |
| C5 | Student t(60) | 3,062 | 8,434 | 1,989 | 1,041 |
| C5 | Per-pixel shape | 3,924 | 7,920 | 1,737 | 945 |

[C4 all-frame scores](c4/descriptive.csv) · [C5 all-frame scores](c5/descriptive.csv)

## Do the residual gains repeat?

The second calculation re-estimated the median, clipping threshold, AD decision and parameters using 800 C4 or 8,000 C5 exposures per pixel. The other 199 or 2,000 exposures were used only for scoring. All pixels use the same positions in the archived frame order. No pixels were pooled to estimate a common distribution.

**Among training AD non-rejects**, Gaussian had the lowest mean held-out TV of the seven single-component shapes for both cameras. For C4, Gaussian gave 13.560% and t(60) gave 13.570% across 52,534 pixels. For C5 the figures were 3.624% and 3.656% across 51,655. C4 log loss slightly favored t(30) by 0.00051 nats per frame. The data support a useful Gaussian approximation without establishing exact normality.

**Among training AD rejects**, the table uses identical pixels across all columns. The last column lets the pixel choose 1, 3, 5 or 7 using training BIC. TV is a percentage.

| Camera | Shape | 1 | 3 | 5 | 7 | Chosen order |
|---|---|---:|---:|---:|---:|---:|
| C4 | Gaussian | 16.838 | 15.256 | 15.306 | 15.332 | 15.309 |
| C4 | Student t(8) | 16.015 | 15.461 | 15.514 | 15.540 | 15.461 |
| C4 | Student t(30) | 16.411 | 15.272 | 15.330 | 15.357 | 15.328 |
| C4 | Student t(60) | 16.596 | 15.261 | 15.315 | 15.342 | 15.319 |
| C4 | Logistic | 15.992 | 15.513 | 15.565 | 15.593 | 15.502 |
| C4 | Generalized normal 1.8 | 16.345 | 15.303 | 15.361 | 15.390 | 15.343 |
| C4 | Generalized normal 2.2 | 17.471 | 15.299 | 15.321 | 15.337 | 15.310 |
| C4 | Per-pixel shape | 15.926 | 15.286 | 15.332 | 15.359 | 15.348 |
| C5 | Gaussian | 13.360 | 5.030 | 4.607 | 4.529 | 4.550 |
| C5 | Student t(8) | 10.033 | 5.403 | 5.251 | 5.226 | 5.213 |
| C5 | Student t(30) | 11.648 | 4.929 | 4.628 | 4.575 | 4.582 |
| C5 | Student t(60) | 12.343 | 4.952 | 4.601 | 4.537 | 4.551 |
| C5 | Logistic | 10.553 | 5.679 | 5.531 | 5.510 | 5.493 |
| C5 | Generalized normal 1.8 | 12.242 | 5.055 | 4.750 | 4.700 | 4.696 |
| C5 | Generalized normal 2.2 | 14.726 | 5.372 | 4.793 | 4.675 | 4.737 |
| C5 | Per-pixel shape | 9.646 | 4.741 | 4.558 | 4.524 | 4.541 |

- **C5**. Among 13,881 rejects, allowing up to seven Gaussians reduced mean TV from 4.626% to 4.550% (−0.076 percentage points, 95% spatial interval −0.087 to −0.065). Mean squared probability residual sum fell from 0.0005305 to 0.0005129. Log loss improved by 0.000819 nats per frame. Of the 1,063 pixels selecting seven, 897 improved and 166 worsened. Mean TV in this subgroup fell from 7.519% to 6.527%. Only 297 had every side weight at least 1% and adjacent shifts separated by at least 1 ADU. Of those, 276 improved. Even this stricter check does not establish seven visible modes or traps.
- **C4**. Among 13,002 rejects only two selected seven Gaussians. One improved. The mean gain across all rejects was 0.00012 percentage points, with the interval spanning zero. Three Gaussians had the lowest average held-out TV of the four fixed Gaussian orders.
- **Bayesian check**. Bayesian inference needs a probability model. We used an empirical Bayes Dirichlet posterior predictive per pixel, centered on its fitted curve. With the Gaussian order chosen by BIC it lowered C5 mean TV from 4.550% to 4.515% (7,910 wins, interval for the change −0.039 to −0.032 percentage points). C4 went from 15.309% to 15.325%. Choosing both shape and order before this correction gave C5 4.513% and C4 15.363%. This corrects the histogram prediction and leaves the fitted peaks unchanged.
- **Widths within one pixel**. In a separate random check of 24 C5 pixels per selected Gaussian order, distinct peak widths improved TV for 13/24 at 3G, 14/24 at 5G and 16/24 at 7G. Mean changes were −0.021, −0.031 and −0.090 percentage points. C4 improved in 10/24, 10/24 and 1/2 respectively. Means and weights stayed fixed. The sample is too small to recommend a universal change.

![C4 test histograms, predictions and signed residual counts](c4/c4-examples.png)

The plotted panels show the paper's ordinary and RTN examples, a previously difficult pixel, and the strongest training case for seven on each camera. The two count axes reflect different test sample sizes. The C4 seven-component example gets worse on the test frames.

[C4 repeatability scores](c4/scores.csv) · [C5 repeatability scores](c5/scores.csv) · [C4 width fits](c4/widths.json) · [C5 width fits](c5/widths.json)

## Scope and evidence

All six FEL jobs completed on CPUs. They used 358 of 2,760 requested wall seconds summed across serial jobs, 1,774 CPU-seconds and 0 GPU-hours. Fitting occupied 271.36 seconds including the pilot and a superseded run. See [settings, resource details, checks and replay](replay.md) and [checksums](checksums.sha256). The experiment UUID is `01a28540-6c21-72c5-95f8-2cfcf4589540`.

Treat the shape comparisons as exploratory. A pilot informed the shape grid, and the optimization procedure was improved during the study. A second acquisition is needed to evaluate transfer. Histograms alone discard switching times. The experimental solver leaves the production RTN decisions unchanged.
