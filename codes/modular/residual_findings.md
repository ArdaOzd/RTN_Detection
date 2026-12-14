# Do the fitted curves describe the C4 and C5 histograms?

12 December 2026 · [Print atlas](../../results/singular/reports/RTN-residual-atlas.pdf) · [Interactive plots](../../results/singular/reports/explorer.html) · [Pixel results](../../results/singular/reports/pixels.csv) · [Counts and models](../../results/singular/reports/residual-data.json)

**Most ordinary histograms are well described. Some high-error C5 fits miss entire bands of signal.** All six refined solvers selected the same family on each of the 200 sampled pixels. In 198 cases, every solver predicted counts within 0.1 of GPU trust region at every scored bin. The largest difference was 4.99 counts for C5-090. On the hardest C5 examples the agreement means that changing the solver alone is unlikely to repair the missing shoulders.

![Four five-component fits showing the difference between good alignment and systematic errors](../../results/singular/reports/preview.png)

The green line shows the total fit. The lower bars show the signed difference after weighting. Orange means the curve predicts too few counts. Blue means it predicts too many. Small black ticks show where peaks reappear in both frame subsets. Each panel has its own vertical scales.

## Full blocks and selected pixels

This analysis reuses the [six-solver study](solver_benchmark.md) and its verified second-round results. Refinement gave selected pixels another fit attempt from additional starting values. The same saved histograms, candidate indices and zero-based sensor coordinates were used throughout. The explicit-center-weight variant was excluded.

| Screened population | Rows and columns | Frames | Pixels | Median Q | 99th percentile Q | Q ≥ 2 |
|---|---|---:|---:|---:|---:|---:|
| C4 | 0–255 | 999 | 14,432 | 0.838 | 1.546 | 7 (0.049%) |
| C5 | 256–511 | 10,000 | 14,526 | 0.978 | 4.072 | 1,086 (7.476%) |

Per camera, IDs 001–010 are the largest errors per degree of freedom (Q). IDs 011–020 are the largest remaining total weighted errors (SSE). IDs 021–100 are 80 evenly spaced ranks across the remaining Q values, highest first, including both endpoints. Selection uses the refined GPU trust-region fit. The other five methods are compared on those exact pixels. The two targeted groups deliberately emphasize problems. Use the full screened populations above to estimate how often a large Q occurs on these blocks.

| Selected group | Close overlay | Inspect | Large mismatch | Median Q | Median TV | Median adjacent-bin correlation | Median split correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| C4 targeted, 20 | 4 | 9 | 7 | 1.921 | 10.17% | −0.022 | 0.202 |
| C4 rank-spaced, 80 | 75 | 5 | 0 | 0.837 | 6.76% | −0.026 | 0.015 |
| C5 targeted, 20 | 0 | 0 | 20 | 8.840 | 11.70% | 0.826 | 0.676 |
| C5 rank-spaced, 80 | 67 | 7 | 6 | 0.977 | 1.96% | −0.049 | 0.101 |

C5 has ten times the frame count to within rounding. Its empirical frequencies fluctuate less, and its weighted residuals can expose small but systematic departures. The two metrics measure different things. Q compares departures to the observed count scale. TV measures how much probability would have to move to make the histograms agree. A larger Q alone cannot establish that one camera has worse data or more RTN.

## What the plots show

- **C4-020 and C5-048** both have good alignment of the three dominant peaks. For C4-020 the shared peaks are near −28, 0 and +27.5 ADU. The fitted maxima are at −26.85, +0.05 and +26.95 ADU. The extra components describe shoulders. A five-component label here supports a three-peaked shape.
- **C4-001** has the highest Q on C4. The central hump is recognizable, but the bin at −7 ADU has 3 counts against 13.94 predicted. That bin alone contributes 45% of the weighted SSE. One sharp local error can dominate a short, sparsely sampled histogram.
- **C4-011** has the largest C4 SSE and a moderate Q of 1.455. Its 5G solution puts 9.9% of the probability outside the measured grid, equivalent to about 99 observations. The model places two centers beyond either edge, and only the core peak repeats across subsets. Treat the outer components as unsupported. C4-042, C4-055 and C4-097 also exceed 1% outside.
- **C4-015 and C4-016** pass the residual thresholds, yet each curve merges two repeatable peaks into one substantial maximum. Their broad shoulders warrant a closer look if individual states matter.
- **C5-001** predicts too few observations at zero (266 vs 328) and too many at −8 ADU (157 vs 77). The alternating bands of residuals from the middle to both wings show the mismatch in shape. Its Q is 12.16 and TV is 18.14%.
- **C5-002 and C5-003** miss broad shoulders around ±32 ADU and signal near ±62 ADU. The first has 52 counts against 0.53 predicted at −32 ADU. C5-002 and C5-015 each have five fitted maxima and five repeatable peaks, but only three positions agree within 4 ADU in each case.
- **C5-007 and C5-008** each have one main peak and Q above 9. Their residuals reverse sign across the central region. The shape problem also affects compact histograms.
- **C5-017 through C5-020** show broad positive residuals between separated peaks. Linear count plots can hide these low-density regions. Use the explorer's log-count option to inspect the wings. Even C5-052, with Q of 1.08, has 18 observations against 3.35 predicted at +24 ADU.

### How many peaks are supported?

| Camera | Selected 1G / 3G / 5G | 3G with one fitted mode | All fitted modes and shared peaks match | Relative uncertainty warning | Active bound |
|---|---:|---:|---:|---:|---:|
| C4 | 40 / 58 / 2 | 50 of 58 | 92 of 100 | 52 | 6 |
| C5 | 28 / 43 / 29 | 37 of 43 | 77 of 100 | 33 | 22 |

Among the 132 selected multi-component fits, only C5-004 has a separate fitted maximum matched to a repeatable peak for every Gaussian component. Even there the overall Q is 9.90. A fit can locate peaks and still miss their shapes. The smoothing and support rules can suppress weak or overlapping states. These counts describe the selected histograms and cannot establish the number of physical traps. Time-ordered transitions would provide different evidence.

### A repeated C5 row pattern

Sixteen of the 20 targeted C5 cases form eight same-column pairs. Every pair starts on an odd sensor row. C4 has no such pair among its 20 targeted cases. The aligned residual profiles below use the overlap of the two scored grids after subtracting each fitted center, with linear interpolation at integer ADU offsets.

| C5 IDs | Rows | Column | Residual correlation |
|---|---|---:|---:|
| 002 / 003 | 261–262 | 501 | 0.935 |
| 010 / 014 | 307–308 | 410 | 0.898 |
| 015 / 016 | 315–316 | 506 | 0.882 |
| 017 / 019 | 341–342 | 396 | 0.904 |
| 009 / 004 | 347–348 | 347 | 0.897 |
| 018 / 020 | 357–358 | 413 | 0.901 |
| 013 / 012 | 375–376 | 373 | 0.774 |
| 001 / 011 | 457–458 | 362 | 0.907 |

Across all screened pixels, Pearson correlation of neighboring log Q values on C5 was 0.625 for odd-to-even vertical pairs (6,122), 0.020 for even-to-odd pairs (1,579) and 0.028 horizontally (3,194). The corresponding C4 correlations were −0.014, 0.002 and −0.002. Both endpoints had to pass screening. The asymmetry in the eligible pair counts matters. This is an exploratory observation on a selected population, and the physical cause remains unknown.

The largest reduction in weighted SSE available to any of the 20 targeted C5 pixels from any saved 1G, 3G or 5G result across all six solvers was 2.11%. This comparison even allows alternatives rejected by model review. For 12 of 20 targeted C4 pixels at least one alternative lowered raw SSE by 10% or more. Extra degrees of freedom can reduce training SSE without improving prediction.

#### Comparing the two neighbors of the same pixel

On 13 December 2026 we checked whether the specific pairing survives a comparison that holds the center pixel fixed. We retained only C5 pixels with Q ≥ 2 for which both vertical neighbors were also screened. Each row of the table compares the same centers in both directions. Counts in the two neighbor columns can overlap.

| Center row, zero-based | Eligible high-Q centers | Previous row also Q ≥ 2 | Next row also Q ≥ 2 |
|---|---:|---:|---:|
| Odd | 62 | 5 (8.1%) | 41 (66.1%) |
| Even | 125 | 62 (49.6%) | 4 (3.2%) |

The stronger association reverses direction with row parity, as expected if the pair boundaries are odd row *r* and even row *r* + 1. This comparison controls which neighbors are available. It still describes screened triples on one block. The triples overlap, so they cannot be treated as independent experimental replicates.

![Three consecutive pixels at C5 column 501 with histogram fits and residuals](../../results/singular/reports/c5-paired-rows.png)

In the nine bins from −36 to −28 ADU, row 261 has 340 observations versus 19.18 predicted and row 262 has 323 versus 16.78 predicted. At +28 to +36 ADU the respective totals are 310 versus 23.71 and 300 versus 21.75. Row 263 has a compact single peak and Q of 1.009. It was added as a neighboring comparison and is outside the original targeted pair. Reproduce the figure and table with [the matched-neighbor check](paired_rows.py) using `python3 -m codes.singular.paired_rows` with the original archives and Matplotlib.

**Next checks.** Compare synchronized traces within each pair against adjacent unpaired rows before assigning a sensor mechanism. Compare common and unequal Gaussian widths on withheld frames, and test a fixed wider scoring grid that includes empty bins before interpreting distant side components. These would be new experiments.

## Scoring and reproducibility

The histogram has 1 ADU bins after subtraction of the pixel median. Samples beyond ten sample standard deviations from the median were replaced by that median. The fit uses a shared width, symmetric displacements and separate side masses. The center receives the remaining mass. The final family minimizes the recorded BIC score after the covariance and coincident-shift checks.

For observed count $y_b$, frame count $N$, mixture density $f$, bin center $x_b$, bin count $B$ and parameter count $p$,

$$
r_b = \frac{y_b - N f(x_b)}{\sqrt{y_b + 1}}, \qquad
S = \sum_b r_b^2, \qquad Q = \frac{S}{B-p}, \qquad
\mathrm{BIC}_{\mathrm{recorded}} = S + p\log B.
$$

Here $p$ is 2, 5 or 8. The fit objective evaluates the density at scored bin centers. It does not penalize probability outside those bins directly. TV integrates the Gaussian mixture over the actual bin edges and adds its two outside tails to the absolute differences before dividing the sum by two. The CSV reports TV and outside probability in percent. The five-bin window columns give the largest absolute five-bin difference with its sign, in percentage points, and the corresponding differences at that location in the two frame subsets.

- **Large mismatch** means Q ≥ 2 or the largest absolute residual ≥ 5. **Inspect** flags any remaining case with Q ≥ 1.5, absolute residual ≥ 4, or outside probability ≥ 1%. **Close overlay** includes the remainder. These thresholds guide inspection. Observed-count weighting, clipping, fitted model selection and possible temporal dependence preclude reading Q as a calibrated significance test.
- **Modes** use a 0.05 ADU grid inside the scored range. Each retained maximum has at least 10% local prominence relative to its own height and reaches 0.5% of the tallest maximum. The [peak detector](science_temporal.py) smooths counts with a 2 ADU Gaussian, requires 10% local prominence, at least 6 counts or 0.5% of observations within two bins (whichever is larger), and at least two counts on each side within four bins.
- **Shared peaks** match one-to-one within 4 ADU across two frame subsets. The smaller subset takes the final fifth of each of five consecutive blocks in saved frame order, giving 800/199 frames on C4 and 8,000/2,000 on C5. Matched midpoints are paired with fitted modes using the same tolerance. Split correlation compares residual vectors against the same full fit scaled to each subset size. This is a consistency check with shared fit information. The [earlier study](solver_benchmark.md) reports independent train-only fits for prediction.
- **Uncertain** means a covariance-based standard error exceeds 20% of a non-center parameter's magnitude. A **bound** means a fitted parameter reached a limit. Neither flag alone invalidates the combined curve.

The [extractor](residual_atlas.py) verifies the archived digests, candidate indices, coordinates and all 1,200 selected scores. The [renderer](render_residual_atlas.py) needs only the supplied JSON, NumPy and ReportLab. The narrative applies to this frozen selection. With the verified archives available, run the following from the repository root. The first command requires SciPy. No optimization or frame ingestion runs here.

```sh
python3 -m codes.singular.residual_atlas
python3 -m codes.singular.render_residual_atlas
```
