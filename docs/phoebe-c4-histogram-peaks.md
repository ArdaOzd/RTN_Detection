# Peak audit of 19 C4 pixels classified 5G by the archived GPU fitter

11 December 2026

None of the 19 plotted pixels shows five resolved peaks. Every observed histogram has one supported maximum at 2 ADU smoothing. Each of those maxima recurs in both halves and all 1,000 whole-block resamples. The returned GPU 5G density has one maximum for ten pixels, two for four pixels, and three for five pixels. Seven GPU curves place at least one maximum outside the observed ADU range. The CPU 3G density has one maximum for 17 pixels and three for two pixels.

## Which pixels were replayed

The [original comparison](phoebe-gpu-migration-report.md#matched-initial-fits-on-24-real-c4-pixels), committed at `87e93e6`, formed one deterministic batch of 24 C4 pixels. The historical CPU selected 3G on all 24. The archived GPU fitter selected 5G on 19 at up to 600 updates per start with three starts. It selected 5G on 11 at up to 120 updates with one start. The histograms cover the 19 higher-budget 5G selections from the fit of all 24 together. The original run retained aggregate statistics. The follow-up records coordinates and fit coefficients from a replay of the preserved original harness.

Ten of the 19 plotted pixels were also 5G at the lower budget. One pixel classified 5G at the lower budget was classified 3G at the higher budget.

The replay read the same 999-frame C4 acquisition, tile 0, in ascending lexicographic filename order. Coordinates use zero-based `x` for column and `y` for row. As the tile begins at the active image origin, these are also active-image coordinates. The historical C4 preprocessing replaces clipped samples with the temporal median using the tile-wide threshold of ten times the median temporal sample standard deviation. It then subtracts the pixel median. The stable Anderson–Darling screens at seeds 0 and 1 retain 14,013 coordinates in common. The sampler uses one draw from each of six row bands by four column bands in row-major order, with `default_rng(314159)`. Dither only enters candidate screening.

The replay used the historical C4 fit functions from cell `6 (7)` at Git revision `e1d6679a968f`, and the archived `gpu_codes/fit_gaussian_gpu.ipynb` helper. It kept the C4 starts and limits, Torch seed `314159`, learning rate `0.017`, patience 60, and delta `1e-6`. It matched the saved selection statistics and all aggregate fit statistics at both optimizer budgets, including label counts, paired SSE statistics, and the effect of the GPU pseudocount. Both sets of fits are initial selections before covariance review. [Original replay settings and source fingerprints](phoebe-gpu-migration-report.md#controlled-cuda-checks)

## Reading the overlays

The bars use the clipped, median-centered, undithered observations. The display has one 1-ADU bin per integer center, including both endpoints. Bar heights are counts divided by 999 and by the 1-ADU bin width. The CPU and GPU curves are evaluated from the returned coefficients on the same display axis. The CPU fitted its own per-pixel histogram with weighted least squares. The GPU fitted a common grid across the 24-pixel batch with a pseudocount per bin and an unweighted objective.

The GPU's five thin lines show the weighted Gaussian components used in its forward pass. Their sum is the solid GPU density. The dashed CPU density is the sum of its three components. Individual component centers can lie under a single broad peak or on its shoulder. The GPU helper can also remember an objective from an earlier optimizer step while returning final-step coefficients. The overlay uses those returned coefficients, including the helper's effective weight scaling. [Fit and scoring differences](phoebe-gpu-migration-report.md#fit-objective-model-selection-and-convergence)

## Counting peaks

For each fitted density, count positive-to-negative crossings of the derivative of the sum. A five-component fit can yield fewer than five such maxima. For the observations, smooth the 1-ADU counts with a Gaussian of standard deviation 2 ADU. Keep local maxima with topographic prominence at least 15% of their height, at least 15 observations within 2 ADU of the peak bin, and at least three observations on each side within 4 ADU. Check the same counts over bandwidths of 1, 1.5, 2, 2.5, 3 and 4 ADU. In a separate sensitivity check, relax the support to eight nearby observations and one on each side, and use 5% prominence.

A peak counts as repeatable if it matches a gated maximum within 4 ADU in both 500/499-frame halves, and in at least 80% of 1,000 resamples of ten contiguous filename-order blocks. Use one-to-one matching and scale the sample count thresholds to each half. The blocks contain nine groups of 100 frames and a final 99-frame group. These are filename-order stability checks. This audit uses the ordered filenames and does not verify acquisition times from the FITS headers. Resampling frequencies describe the observed data under this rule. The bandwidth, minimum separation implied by smoothing, and support thresholds limit the resolution of weak or close peaks. Distinct histogram peaks alone also leave the underlying switching states and dwell times undetermined.

At 1 ADU smoothing, four pixels had two supported peaks, and at 1.5 ADU one pixel had two. At 2.5 through 4 ADU each pixel had one. With the relaxed criteria, the highest count across all bandwidths was four at 1 ADU, at `(222,107)`. The secondary bump near −18 ADU at `(183,236)` passed the primary criteria at 1.5 ADU and only the relaxed criteria at 2 ADU. The unsmoothed bin counts have 6 to 16 local maxima per histogram, including fluctuations between adjacent bins. The fitted Gaussian widths were 3.54 to 5.73 ADU across the overlaid curves.

## Results by pixel

Trial is the zero-based position in the 24-pixel batch. GPU 5G mode counts describe the total density at 600 updates and three starts. The last column gives the sole supported and repeatable observed maximum at 2 ADU smoothing.

| Trial | x | y | GPU label at 120 × 1 | CPU 3G modes | GPU 5G modes | GPU modes outside observed range | Observed maximum (ADU) |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| 1 | 68 | 39 | 5G | 1 | 1 | 0 | 0.1 |
| 2 | 182 | 37 | 3G | 1 | 3 | 1 | -0.7 |
| 3 | 209 | 13 | 5G | 1 | 2 | 0 | -0.7 |
| 5 | 87 | 69 | 3G | 1 | 1 | 0 | 0.2 |
| 6 | 128 | 74 | 5G | 1 | 2 | 0 | 0.4 |
| 7 | 234 | 77 | 5G | 1 | 2 | 1 | -0.9 |
| 8 | 52 | 107 | 5G | 1 | 2 | 1 | -0.4 |
| 9 | 78 | 90 | 3G | 1 | 1 | 0 | 0.3 |
| 10 | 153 | 119 | 5G | 1 | 1 | 0 | -0.9 |
| 11 | 222 | 107 | 5G | 1 | 1 | 0 | 0.2 |
| 12 | 32 | 142 | 3G | 1 | 3 | 2 | -0.9 |
| 14 | 182 | 159 | 5G | 1 | 3 | 1 | 0.2 |
| 15 | 227 | 134 | 3G | 1 | 1 | 0 | -1.2 |
| 16 | 45 | 204 | 3G | 1 | 1 | 0 | -0.4 |
| 17 | 112 | 188 | 3G | 1 | 3 | 2 | -0.5 |
| 18 | 143 | 175 | 3G | 3 | 1 | 0 | -1.2 |
| 21 | 83 | 243 | 5G | 1 | 3 | 2 | -0.3 |
| 22 | 183 | 236 | 5G | 3 | 1 | 0 | -0.6 |
| 23 | 233 | 241 | 3G | 1 | 1 | 0 | 0.0 |
