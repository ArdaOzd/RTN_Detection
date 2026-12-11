# Why the early Phoebe GPU RTN results diverged

11 December 2026

The saved C4 GPU run selected 14,693 candidates and assigned 14,688 of them to 3G or 5G before covariance review. The historical CPU run on the same acquisition and tile selected 14,432 and kept 1,927 in 3G after review. In five replays using the same real C4 frames and paired dither, the archived float32 Anderson–Darling code added 261–270 candidates by rounding tail probabilities to zero or one. That reproduces the scale of the saved 261-pixel screening gap.

After screening, the trial changed the histogram targets, fit objective and model limits, then skipped the review that demoted most of the historical CPU's initial mixtures. In a bounded test on real C4 pixels deliberately selected for their CPU labels, all eight initial CPU 1G fits became 3G even with the GPU choice limited to 1G and 3G. The C5 Scheduler run started with a different tile. The later batched fitters also have a histogram indexing error that can move counts between pixels.

For a faithful retry, first align the frame manifest and tile, then compare preprocessing and AD on identical dither. Fix histogram isolation before fitting. Port the CPU objective and model limits with the solver held fixed, verify covariance and global downgrades, then test a GPU solver against that reference. [Replay and acceptance checks](#replay-and-acceptance-checks)

## The four Phoebe trials

Paths in this report are relative to Phoebe's project data root unless they link to a file in this checkout. The four requested directories contain 51 notebooks and 12 Python files. `gpu_codes` also has two CSV files and a PNG from the learning-rate sweeps. The recursive inventory found no scheduler submission file, job log, or serialized per-pixel fit archive in the four directories. The notebook fit cells and the saved outputs are the main evidence for how the trials ran.

| Directory under `CODES/` | Entry point and active fit variant | Settings in the surviving source |
| --- | --- | --- |
| `gpu_codes` · 10 notebooks | `main_full_gpu.ipynb`; `main_full_OPTIM.ipynb` sweeps learning rates. The fitter derives center weight from the side weights and adds one count per histogram bin. | C4 bounds, `n_comp=5`, 10 starts including the base start, learning rate `0.017`, step cap 100 million. |
| `gpu_codes_Scheduler` · 20 notebooks | `main_full_gpu.ipynb` and a separate `used_for_optimization/main_full_OPTIM.ipynb` with its own fitting helper. Main tries Adam, AdamW, and momentum SGD with learning-rate scheduling and restarts inside the fit. | Main selects C5 bounds, `n_comp=5`, 5 starts, Adam/AdamW base LR `0.55`, step cap 1 million per optimizer and start. The nested sweep uses C4 bounds. |
| `gpu_codes_w0` · 21 notebooks | `main_full_gpu.ipynb` and `used_for_optimization/main_full_OPTIM.ipynb`. `fit_gaussian_gpu_different_error.ipynb` is an alternative helper. | Main selects C4 bounds, `n_comp=5`, 10 starts, LR `0.015`, step cap 1 million. |
| `w0_py` · 12 Python files | Marimo `main_full_gpu.py` and `main_full_gpu_OPTIM.py` import `fit_gaussian_gpu.py`. `fit_gaussian_gpu_pixel_loss.py` and `hist_test.py` are separate experiments. | Main selects C4 bounds, `n_comp=5`, 5 starts, LR `0.55`, step cap 100,000. Both apps randomly cap the fit batch at 100 AD rejects. The sweep scans `10⁻⁵` through `10⁻¹` over 100 rates. The app header records Marimo `0.13.14`. |

Each primary notebook runs its local helpers via `%run` in cell `0 (1)`, lines 1–10, then sets the acquisition, bounds, and optimizer in cell `1 (2)`, lines 5–47. `w0_py/main_full_gpu.py` imports the helpers at lines 41–48 and sets the analysis at lines 78–104. `w0_py/main_full_gpu_OPTIM.py` configures the sweep at lines 80–128. All main sources partition a 4,096 × 4,096 region into 16 divisions along each axis and actually loop over tile `0` only. That tile is 256 × 256 at `[0,256) × [0,256)`. Each source uses all globbed `.fits` frames in its selected folders and sets a five-component cap. The C5 paper tile begins at `(256,256)` and the historical C4 model cap is three. Even if each kernel were numerically exact, these two settings already change the comparison.

The notebook preprocessors and executable AD cells match across the three top-level notebook trials and both `used_for_optimization` trees. The nested sweep fitters also match each other. They use basic Adam, occupied-bin loss, and raw weights. The Scheduler main uses multiple optimizers, and the main Scheduler and w0 notebooks use normalized weights and all-bin loss. Learning rates from the nested sweeps therefore describe another fit. The `Untitled` notebooks are scratch checks for learning-rate values or mixture-weight normalization. The plot helpers consume the returned fit records, and the Python apps call the standard helper alongside these utilities. The alternate fitting and histogram experiments are outside the main call path.

## What the notebooks saved

| Trial and output location | AD candidates | Model counts or last verified stage |
| --- | ---: | --- |
| `gpu_codes/main_full_gpu.ipynb`, cell `1 (2)` | 14,693 of 65,536, 22.42% | 5 1G, 3,250 3G, and 11,438 5G. The same cell prints those counts both before and after the disabled review. |
| `gpu_codes_Scheduler/main_full_gpu.ipynb`, cell `1 (2)` | 18,268 of 65,536, 27.87% | Partial 5G optimizer logs. The saved source picks the C5 acquisition on tile 0. No attributable final counts survive. |
| `gpu_codes_w0/main_full_gpu.ipynb`, cell `1 (2)` | 14,693 of 65,536, 22.42% | Partial 5G optimizer logs. Four visible runs reach the million-step cap with 688–782 pixels still active. |
| `w0_py/main_full_gpu.py` | — | The inventory has the app source and helpers. No corresponding saved run output was identified. |

On the matching C4 acquisition and tile, the GPU screened in 261 more pixels than the historical CPU. That is a 0.40 percentage-point difference across the tile and implies at least 261 candidate membership differences. The historical CPU initially selected 786 1G and 13,646 3G fits. After review, it retained 12,505 1G and 1,927 3G fits. Compare the GPU's five 1G fits with the CPU's 786 at the initial stage. The larger gap against 12,505 combines fitting differences with the GPU's skipped downgrade. The saved aggregates cannot tell which individual pixels switched labels. The C5 Scheduler screened 18,268 pixels on its own patch. A difference of 3,738 against the manuscript's 14,530 compares disjoint sets of pixels. [Historical CPU saved counts](conference-paper-provenance.md#acquisitions-and-reported-counts)

The audit found identical model-count stdout in all six visible main and sweep notebooks and their six corresponding checkpoints, all with execution count 11. The repeated 11,819 1G, 2,817 3G, and 23 5G sum to 14,659. That total differs from both main-run candidate counts and also appears behind a sweep that raised an error. The main-run evidence is the counts emitted inside cell `1 (2)` and its saved execution path. Saved outputs may survive edits to the source cell.

`gpu_codes/learning_rate_results.csv` records 100 learning rates from 0.01 to 2.5436954 with 14,686 fits per row. Its minimum median SSE is `0.00077208` at LR `0.50215`. `main_full_OPTIM.ipynb`, cell `1 (2)`, records the corresponding 7,885.8-second sweep. `learning_rate_results_1.csv` records 100 rates from 0.001 to 2.5436954 with 14,702 fits per row and has no median-SSE column. The CSVs compare the trial's own objective over a fixed screened batch. They contain no CPU reference or per-pixel trace, so the apparent minimum cannot establish equivalence or recover a winning rate for the historical weighted fit. Source is the two CSVs next to the `gpu_codes` notebook and the `main_full_OPTIM.ipynb` sweep cell.

Phoebe's April–October 2025 Slurm accounting shows three short failed A100 interactive attempts with `gpu_codes` as the working directory. The working directory ties the attempts to that folder. No submission command or log ties them to a saved notebook fit. The finished C4 notebook stream identifies a CUDA device, and the original GPU model, driver, runtime versions, and dither realizations remain unknown.

## The CPU result to reproduce

The paper and the later FEL benchmark used different samples and preprocessing. The comparison below uses the historical notebook algorithm for migration parity and treats the paper and FEL totals as context. Each count covers a 256 × 256 patch. [Conference paper provenance](conference-paper-provenance.md#acquisitions-and-reported-counts) · [FEL benchmark workload](rtn-fel-cpu-benchmark.md#workload)

| Reference | Frames | AD rejects | Final 1G / 3G / 5G |
| --- | ---: | ---: | --- |
| C4 historical Git notebook | 999 | 14,432 | 12,505 / 1,927 / outside model set |
| C5 historical Git notebook | 10,000 | 14,559 | Full 1G count absent from saved output / 3,340 / 706 |
| C5 manuscript and archived figure | 10,000 | 14,530 | 10,484 / 3,340 / 706 |
| C4 current FEL CPU benchmark | 1,000 | 14,496 | 12,523 / 1,973 / outside model set |
| C5 current FEL CPU benchmark | 1,000 | 9,112 | 7,230 / 1,750 / 132 |

The C4 historical run uses 0.01 s dark frames at −10 °C and active rows and columns `[0,256)` after overscan removal. The manuscript gives 1,000 frames. The saved stack has 999. C5 uses 5 s frames at −20 °C and rows and columns `[256,512)` in FITS HDU 1. The FEL benchmark uses a distinct 0.1 s C4 acquisition and a 1,000-frame subset of the C5 acquisition. Its seed is `341203`. The Phoebe CPU copies also retain different runs. `CODES/C4_RTN_analysis.ipynb` takes `[256,512) × [256,512)` and shows 12,953 AD rejects and 1,697 final 3G fits. `CODES/C4_RTN_analysis_new_version.ipynb` shows 12,987 AD rejects and displays a 1,927 3G figure inherited from the Git plot writer. Those displays have separate provenance. [Paper inputs and Phoebe notebook versions](conference-paper-provenance.md#phoebe-notebook-versions) · [FEL benchmark](rtn-fel-cpu-benchmark.md)

The Git notebook blobs at `e1d6679a968f` and `226d6c8cdb32` agree. Notebook cell references in this report give the notebook array index, followed by its one-based position in parentheses. Both count Markdown cells. Line numbers restart at 1 inside the named cell. Python file references start at line 1.

| Stage | Historical CPU contract | Git source cells, zero-based (one-based) |
| --- | --- | --- |
| Clip and center | Work per acquisition group in float64. Compute the pixel median and temporal sample SD (`ddof=1`). C4 uses ten times the median of those SDs across the whole patch. C5 uses ten times each pixel's own SD. Replace outliers by the pixel median, subtract that median, and concatenate the groups. The present CPU code uses per-pixel clipping for C4 as well. | C4/C5 `2 (3)` |
| Screen candidates | Add independent uniform dither on `[-0.5, 0.5)` to each sample. Compute the normal Anderson–Darling statistic with fitted mean and sample SD. Keep strictly `A² > critical_values[-1]`. Saved critical values are 1.088 for C4 and 1.092 for C5. Supply identical dither to both sides in a parity test. | C4/C5 `4 (5)` and `8 (9)` |
| Fit and select | Fit the **undithered** trace on the historical per-ADU histogram density. Use bounded SciPy `curve_fit` with per-bin `sigma = sqrt(count + 1)/(N_included * bin_width)`. Sidelobes are symmetric in position, share a width, and have independent weights. C4 permits 1G and 3G. C5 also permits 5G. Keep the historical edges, starts and bounds, then choose the lowest **unweighted** SSE with a strict comparison in start order. | C4/C5 `6 (7)` |
| Review and downgrade | Across the patch, review covariance-derived parameter errors per model. Compare with the median plus three population SDs (`ddof=0`), or 20% of absolute parameter value with the center mean exempt from the ratio. Refit 5G with at most 3G and 3G with 1G. Recompute the review population on the next pass and stop after a pass with fewer than ten completed refits, or after 100 passes. | C4/C5 `9 (10)` |

Use the fit and review cells themselves as the parity reference. They have two inherited details worth recording in a test. The C4 downgrade calls the fitter with `lr` when a triggering path can leave `lr` undefined. The neutral `lr=0` default is the repair used in the existing CPU comparison. C5 conditionally swaps fitted 5G offsets before scoring, but omits their associated weight pairs and only partially reorders the covariance. Exact migration parity and correction of that 5G behavior are separate experiments. [Historical notebook ranges and baseline decision](rtn-performance-report.md#scope-and-reproducibility) · [Current CPU behavior](rtn-cpu-analysis.md#scientific-baseline)

## Where the calculation changes

### Input geometry and preprocessing

The three C4 mains select the 999-frame paper acquisition `20240328_152543`. The C4 FITS primary HDU is empty, so the historical `getdata` fallback and the new explicit HDU 1 read reach the same compressed image. The documented 64 columns of C4 overscan are on the right, outside tile 0. For this comparison, the earliest confirmed numerical difference is the clipping rule. The GPU clips at each pixel's own `10 * sample_SD`, while the historical CPU uses `10 * median(sample_SD across the patch)`. The later CPU implementation and manuscript use the per-pixel rule. [Historical C4 clip and overscan](rtn-performance-report.md#what-a-performance-change-must-preserve)

The Scheduler main selects the 10,000-frame C5 paper acquisition `20241223_034059` and already differs at pixel selection. Tile 0 reads `[0,256) × [0,256)`. The paper uses tile 17, `[256,512) × [256,512)`. The overlap is zero. Even-length acquisitions also differ in their definition of median. NumPy uses the mean of the two middle observations and `torch.median(..., dim=0)` chooses the lower one. For `[9,10,11,14]` the centered values before clipping are `[-1.5,-0.5,0.5,3.5]` and `[-1,0,1,4]`, respectively. A constant offset within one acquisition leaves the normal AD statistic invariant in exact arithmetic, but can change the clipping decisions or the fit grid. Different offsets across acquisitions can affect the combined screen. The GPU casts decoded values to float32 before these calculations. Source is each notebook's `preprocess_images_gpu.ipynb`, cell `0 (1)`, lines 39–74, and `CODES/w0_py/preprocess_images_gpu.py`, lines 66–101.

The drivers derive output coordinates from the tile index without adding `first_y` and `first_x` to them. Changing the origin to `(256,256)` could read the right C5 window and report the wrong coordinates. Select tile 17 with the original origin during replay, and test the coordinate mapper separately on nonzero origins. Source is notebook `main_full_gpu.ipynb`, cell `1 (2)`, lines 73–77 and 112–113, and `CODES/w0_py/main_full_gpu.py`, lines 119–124 and 136–140.

### Anderson–Darling candidate selection

The active GPU path uses sample SD and the same rounded, sample-size-adjusted critical values as the historical CPU. It adds dither to the screening trace only. Its draws come from Torch and the historical notebook draws come from NumPy. Both saved run histories lack the realized per-pixel noise, so a saved count comparison includes random draw differences.

The active Torch code computes `log(normal.cdf(z))` and `log1p(-normal.cdf(z))` in float32. At a large standardized magnitude the CDF rounds to 0 or 1, which creates `-inf` in the logs and `+inf` in the statistic. A trace can then reject even when the stable statistic falls below the threshold. Compute the tails directly as `log_ndtr(z)` and `log_ndtr(-z)`. Source is each `ad_dithered_gpu.ipynb`, cell `1 (2)`, lines 3–61, and `CODES/w0_py/ad_dithered_gpu.py`, lines 28–91.

### Histogram construction

The historical CPU builds one grid per candidate and keeps empty bins with their assigned uncertainty. The GPU builds a grid from the minimum and maximum across the candidate batch. A distant extent in one pixel can change the scoring grid of all other pixels. `gpu_codes` also adds one count in every bin before normalization. The CPU's `+1` modifies the fit uncertainty without modifying the observed bin counts. Source is `CODES/gpu_codes/fit_gaussian_gpu.ipynb`, cell `1 (2)`, lines 73–107.

The vectorized histogram adds a data-integrity error in Scheduler, w0, the nested sweeps, and the active `w0_py` fitter. With an integer global maximum the stop-exclusive grid ends half an ADU below that value. `bucketize(x, edges) - 1` then emits `B`, although valid bin indices go through `B-1`. Adding `pixel_index * B` turns the overflow into bin 0 of the next pixel. If the overflow occurs in the final column, `bincount` can return an extra bin and the reshape fails. For a constant batch the fallback's left edge equals the samples, so default bucketization yields `-1` for the first pixel and `bincount` rejects it. The historical CPU also omits a pixel's integer maximum with its own edge rule but its histogram counts each pixel independently. The standalone `CODES/w0_py/hist_test.py`, lines 28–52, already filters invalid bin IDs before `bincount`. The active fitter omits the guard. Match NumPy's half-open bins and inclusive final edge before flattening to handle exact boundaries too. Source is the fit helper cell `1 (2)`, lines 124–153 in Scheduler, 116–145 in w0, the nested sweeps' histogram block, and `CODES/w0_py/fit_gaussian_gpu.py`, lines 285–314.

For example, consider two pixel traces `[0,1,3]` and `[0,1,2]` with bin edges `[-0.5,0.5,1.5,2.5]`. Independent counts are `[1,1,0]` and `[1,1,1]`. The flattened indexing instead gives `[1,1,0]` and `[2,1,1]`. Reversing the columns makes the overflow land beyond the end of the array and produces seven bins for a requested 2 × 3 shape. This example ranks above optimizer tuning because it changes the inputs to every subsequent fit on an affected pixel.

### Fit objective, model selection, and convergence

The CPU minimizes a bounded **weighted** least-squares objective and then ranks its solutions by **unweighted** SSE. The GPU fits unweighted losses with Adam-based methods, uses different starts and bounds, and runs an extra 5G model on C4. The w0 family and Scheduler also add an explicit center-weight parameter and normalize side-weight ratios on the forward pass. Their 3G and 5G fits have six and nine stored parameters, compared with five and eight in the CPU. `gpu_codes` retains the historical parameter counts, though it still changes bounds, binning, the target values, and the solver. These changes alter both the fitted curve and the distribution of winning models. Source is the `gaussian_mixture_gpu` definitions and fit helper cell `1 (2)` in each notebook, and `CODES/w0_py/fit_gaussian_gpu.py`, lines 29–167, 194–235, and 317–432.

For example, the C4 historical shifts start at 30, 25, 20, and 15 ADU with bounds `[8,50]`. The historical C5 starts are 70, 42, 25, 15, and 12 with bounds `[8,100]`. The GPU first two shifts start at 15 and 25 and nominally stay in `[10,22]` and `[17,30]`. The w0 C4 width bounds are `[2.25,6.75]` versus `[3,25]` in the historical CPU. The nested sweep code also leaves its in-loop projection commented out. Finally, the fitting loops visit larger models first and use a strict `<` comparison. An exact tie favors the larger model in a GPU fit, while the CPU visits simpler models first. Source is Git cell `6 (7)` and the GPU entry cells and fit helpers above.

Three scoring details complicate the comparison further. The Scheduler and w0 notebook record a sum of squared residuals in `best_loss_epoch`, then multiply it again by the number of occupied bins. That positive factor is common across a pixel's competing models within one fit batch. It scales reported scores and covariance estimates, while the per-pixel ordering for that batch is preserved. Both main w0-style loops normalize the weights during the forward pass, then store the raw parameters from the final step. Across all four main fitters the reported best objective can come from an earlier step while the parameters come from the final one. Plots, reconstructed curves, and covariance calculated from the returned parameters can consequently disagree with the reported best SSE. Source is the active fit cell `1 (2)`, lines 153–188 in `gpu_codes`, 247–328 in Scheduler, and 201–241 in w0, plus `CODES/w0_py/fit_gaussian_gpu.py`, lines 371–431.

`w0_py/main_full_gpu.py` uses a particularly slow and inconsistent update. It computes a common forward pass once, then runs `Adam.step()` over the full parameter tensor for each active pixel before recomputing that pass. Earlier rows can keep moving through momentum during later rows' updates. Later gradients come from the stale forward pass, and the clamp only covers the current row. A per-pixel loop here still operates on one shared optimizer state. Source is `CODES/w0_py/fit_gaussian_gpu.py`, lines 363–419.

### Covariance, refits, and summaries

The GPU estimates errors from a ridge-stabilized inverse of `JᵀJ`, scaled by a residual estimate. The CPU uses the covariance returned by weighted `curve_fit` with its bin uncertainties and the default `absolute_sigma=False`. The GPU Jacobian uses the raw returned coefficients and the full global grid, even where the optimized loss used normalized weights or occupied bins only. In the explicit-weight 1G variants, the prediction fixes the center weight to one but counts it as a third fitted parameter. Its Jacobian column is zero, so the ridge gives that parameter a finite variance without information from the fit. Source is the active fit helper cell `1 (2)`, lines 193–251 in `gpu_codes`, 332–392 in Scheduler, and 246–306 in w0, plus `CODES/w0_py/fit_gaussian_gpu.py`, lines 437–497.

The `gpu_codes` and Scheduler mains gate refitting with `if False`. The w0 notebook and `w0_py` main enable it with a 25% ratio limit and at most 50 passes, compared with 20% and 100 passes in the historical CPU. The enabled mains convert their relative improvement tolerance with `int(delta * 10)`, which evaluates to zero. The helper also groups review within a tile and computes a lower median and sample SD on tensor entries. It expects two base parameters, so it leaves one fitted weight outside the review for each w0 mixture. It passes a single component cap to the pending refit batch, `max(original_components - 2)`. If both a 3G and a 5G pixel need correction, this cap can let the flagged 3G pixel stay 3G. The CPU caps each downgrade separately. A GPU refit also recreates the global histogram over the new subset. Source is `main_full_gpu.ipynb`, cell `1 (2)`, lines 162–212, `iterative_refit_gpu.ipynb`, cell `0 (1)`, lines 94–261, `CODES/w0_py/main_full_gpu.py`, lines 162–185, and `CODES/w0_py/iterative_refit_gpu.py`, lines 120–287.

A clean run of `gpu_codes` also has a startup defect. Its refit helper uses undefined variables as defaults in `iterative_refit_gpu.ipynb`, cell `0 (1)`, lines 42–43. The main imports that helper in its first cell before defining the variables in its second. Evaluating the preserved signature in a fresh namespace raised `NameError`, even though the later main gate disables refitting. The May 16 checkpoint lacks those defaults. This is direct evidence that a saved run and the current live source can differ.

## Controlled CUDA checks

The checks used a Phoebe NVIDIA A100-SXM4-80GB with Python 3.11.13, Torch 2.7.0+cu126, CUDA 12.6, NumPy 2.2.6, SciPy 1.15.3, and Astropy 7.1.0 for the FITS replay.

### Full C4 screening replay

The paired runs read tile 0 from all 999 retained C4 frames. One replay sorted `.fits` paths, used blocks of 1,024 row-major pixels, and drew one shared `RandomState(seed).uniform(-0.5, 0.5)` array per block with each seed from 0 to 4. It compared each step from historical clip plus stable SciPy through the archived CUDA screen. Using the per-pixel clipping rule changed clip masks at 17 pixels and removed 1–2 AD candidates per seed. The median agreed for all pixels, and float32 conversion and stable float32 tail arithmetic caused zero candidate changes at the 1.088 cutoff. The unstable CDF alone added 261–270 candidates and removed zero. The end-to-end net difference was +260 to +268.

A second replay ran the full archived `preprocess_images_gpu` and `ad_dithered_gpu` functions using their original unsorted glob and CUDA dither. It reset the same CUDA generator state between each pair. The sole substitution was `log_ndtr(z)` and `log_ndtr(-z)` in the reduction.

| CUDA seed | Archived candidates | Stable tail candidates | Added by the archived tail calculation |
| ---: | ---: | ---: | ---: |
| 0 | 14,686 | 14,429 | 257 |
| 1 | 14,705 | 14,435 | 270 |
| 2 | 14,713 | 14,443 | 270 |
| 3 | 14,708 | 14,452 | 256 |
| 4 | 14,695 | 14,433 | 262 |

All 256–270 added candidates per seed had an infinite statistic on the archived path. The stable path produced no infinities. Changing only the Torch seed changed 919–945 candidate memberships against seed 0, even though the totals were close. The evidence explains the scale and direction of the saved 261-pixel count difference. The saved executable state and its dither remain unknown, so historical masks cannot be reconstructed from these replay counts.

### Matched initial fits on 24 real C4 pixels

For a bounded fit comparison, intersect the stable historical AD masks for seeds 0 and 1 from the sorted replay. This retains 14,013 coordinates. Split the flat-index grid into six row groups and four column groups with `numpy.array_split`, iterating row groups first. Use `default_rng(314159).choice` once per stratum from its retained coordinates in row-major order. Pass the same 24 clipped, centered, undithered traces to the historical C4 fit cell and the archived `gpu_codes` fitter. Use its C4 start and bounds, LR `0.017`, patience 60, and delta `1e-6`, with Torch seed `314159`. The current C4 CPU fitter agreed with all the historical labels on this sample.

| Fit settings | Initial model counts | Median of GPU/CPU per-pixel unweighted density SSE, with the GPU choice limited to 1G/3G | Median of GPU/CPU per-pixel weighted SSE, with the same limit |
| --- | --- | ---: | ---: |
| Historical CPU, 1G/3G | 24 3G | 1.000× | 1.000× |
| `gpu_codes`, up to 120 updates, 1 start | 13 3G, 11 5G | 1.094× | 2.138× |
| `gpu_codes`, up to 600 updates per start, 3 starts | 5 3G, 19 5G | 1.073× | 1.919× |

The [19-pixel histogram audit](phoebe-c4-histogram-peaks.md) follows up on the 600-update comparison and counts peaks in the observed histograms and both fitted densities.

Selecting only 1G or 3G from the same GPU scores gives 24 initial 3G labels at both budgets. The table evaluates those returned curves on each pixel's CPU histogram and with its CPU uncertainties. With the larger budget, 21 of 24 have larger unweighted SSE and 23 have larger weighted SSE. Adding one count per global bin alone changes the normalized target by a median total absolute difference of 0.072 across bins. Rescoring isolates the effect of allowing 5G in selection. The remaining SSE gap includes changes to the histogram, objective, bounds and solver.

A second test deliberately enriched for initial 1G fits. From the same 14,013 coordinates in row-major order, draw up to 256 without replacement with `default_rng(314159).choice`. In draw order, fit with the historical CPU and take the first eight 1G and eight 3G fits. Both quotas were met after 118 draws. At the larger GPU budget, the eight CPU 1G fits became five 3G and three 5G, and the eight CPU 3G fits became one 3G and seven 5G. Limiting the choices on the same GPU scores to 1G and 3G still gave 3G on all 16. In the 1G cohort, each chosen GPU curve lowered the unweighted SSE on the common CPU histogram and raised the weighted SSE. The median paired ratios were `0.854×` and `1.968×`, respectively. These samples cover initial fits of screened pixels. A full-patch comparison still needs covariance review and a coordinate-level final result.

### Synthetic fits and isolated faults

Four traces contain 1,200 samples each. They are a single Gaussian, a 3G mixture, a 5G mixture, and a single Gaussian with one 26 ADU excursion. The script fixes the NumPy and Torch seeds at `314159`. The SciPy reference follows the historical C5 fitting contract. All GPU fitters use the same Scheduler C5 starting vector and bounds, with the center-weight entry deleted for `gpu_codes`. Main helpers use their configured LR. Alternate helpers use their parent main's rate, with `0.017` chosen for the Scheduler sweep. Each gets one start and at most 120 updates per model or optimizer, with patience 60 and delta `1e-8`. The test passes all four traces through fitting independently of the screen.

| Fit path | Four selected labels in trace order |
| --- | --- |
| CPU fit reference | 1G, 3G, 5G, 5G |
| `gpu_codes` | 5G, 5G, 5G, 5G |
| Scheduler main helper | 3G, 5G, 5G, 1G |
| w0 main helper | 1G, 5G, 5G, 1G |
| `w0_py` main helper | 5G, 5G, 3G, 3G |
| Scheduler sweep helper or unselected `w0_py` pixel-loss helper | 1G, 3G, 5G, 1G |

The alternate w0 error estimator raised a `torch.func` error when it called `requires_grad_()` inside a transform. The capped fit outcomes expose divergence on identical traces. They do not measure how often a historical GPU optimizer reached its stopping criterion or how often these labels occur on real data.

- **AD on the same dither.** SciPy produced `[0.304327, 23.376123, 36.652934, 0.297341]`. The preserved CUDA function gave `[0.304443, 23.376221, 36.653076, inf]`. At 1.088 the masks contain two and three rejects respectively. The extra reject is the Gaussian with the excursion.
- **Actual histogram code.** The CPU-stage `bucketize` block inside the CUDA fit used the fixture `[[0,0],[3,1],[1,1]]` as two columns. It returned `[1,1,0]` and `[2,2,0]` in Scheduler, where independent binning gives `[1,1,0]` and `[1,2,0]`. Reversing the columns raised the expected reshape error. Filtering out-of-range bin IDs before flattening restored independent counts and made both orders work in a w0 ablation. The original `torch.histogram` version keeps counts in their own columns and adds the pseudocounts.
- **Reported score versus returned parameters.** On the 5G trace, the Scheduler 5G result reported SSE `0.056125`. Re-evaluation of the returned coefficients after weight normalization on its own full grid gives `0.000870`. It used 68 occupied bins. The saved score includes the extra occupied-bin factor and may correspond to an earlier iterate. Its returned raw weights sum to `1.2161`. The w0 5G result reported `0.056115` and recalculated as `0.000825` after normalization. Its raw weights sum to `1.1094`.
- **Two one-change tests.** In a w0 run at LR `0.55` with 300 updates, keeping only the best iterate's normalized weights dropped the returned 5G curve's SSE from `0.003876` to `0.000775` on the 3G control. The recorded score and the 5G label stayed the same. In the `w0_py` main fitter, reversing the same four input columns and mapping them back changed three labels. This confirms batch-order dependence under the bounded fit.

The optimization cost was also visible in the historical logs. Scheduler completed about 6.22 million visible 5G updates across four Adam runs, four AdamW runs, and three momentum SGD runs. The three SGD runs used 3 million updates without any recorded improvement over the best scores from the earlier arms. Record each arm's improvement and convergence against the same weighted objective before deciding which arms to keep.

## Replay and acceptance checks

Use the [bounded probe](../scripts/probe_phoebe_gpu_trials.py) from a CUDA allocation with read access to the four original directories. It takes the path to `CODES`, loads the named function definitions without executing notebook setup or allocating FITS stacks, and prints JSON for four synthetic traces. The default tests the four main helpers. Use `--port scheduler_sweep --port w0_different_error --port w0_pixel_loss` to replay the alternate helpers. The two nested sweep fitters share source. The CPU reference uses `rtn.fit` from checkout `5592d48` and `threadpoolctl` 3.8.0 alongside the runtime versions above.

```sh
: "${RTN_PHOEBE_CODES:?Set to the CODES directory on Phoebe}"
PYTHONPATH=. python3 scripts/probe_phoebe_gpu_trials.py --codes "$RTN_PHOEBE_CODES" --steps 120
```

1. **Freeze the acquisition and coordinate map.** Capture ordered FITS lists and group boundaries for the exact C4 999-frame acquisition and C5 10,000-frame acquisition in the [paper provenance](conference-paper-provenance.md#acquisitions-and-reported-counts). Compare the same native C4 tile 0 and C5 tile 17. Check decoded physical pixel values and the reported row and column coordinates, including a nonzero origin and an empty tile. Record candidate coordinates and any deterministic subset selection.
2. **Check preprocessing and AD in isolation.** Compare clip masks and centered float64 samples using the chosen historical clipping contract and the midpoint median for even lengths. Feed the same dither array to stable float64 CPU and CUDA implementations. Require finite statistics on the valid tail fixture and matching candidate coordinates. Inspect any statistic close enough to the strict cutoff to be sensitive to rounding.
3. **Isolate histograms before changing the solver.** Require the same bin edges, counts, occupied and empty bins, and match the historical `sigma` per bin. Test a maximum on the last edge, just outside each edge, and in the last candidate. Exercise constant traces and reorder the candidates and batch boundaries. A pixel's histogram should stay identical when neighboring candidates change.
4. **Hold the weighted solver fixed.** Pass the candidate histograms to the existing CPU fit and review first. Compare start ordering, bounds, weighted cost, actual unweighted SSE at the stored parameters, winning component count, and covariance. Compare global refit thresholds, exact counts per pass, and the per-pixel downgrade cap. Then introduce a GPU solver and repeat those checks before measuring full-tile throughput. Use the same initial conditions, preserve the best measured coefficients, and recompute scores for exactly those coefficients.
5. **Measure larger runs after numerical acceptance.** Start with a small deterministic candidate set spanning clean and near-tied fits, wide shifts, and rare or weak side populations. Then run one full tile per camera. Record coordinate agreement, label confusion, parameter and covariance differences, wall time by stage, optimizer steps, and peak device memory. Compare throughput with the same manifest, stage boundaries, and completion criterion. The archived LR sweep and existing FEL benchmark used different workloads.

### Source fingerprints

The audit took a read-only source snapshot on 11 December 2026. For each inventory digest, sort the original visible `.ipynb` and `.py` paths relative to `CODES` and hash the resulting `sha256sum` lines in path order. Include the nested sweep directories and exclude hidden checkpoints and environment or cache directories. The notebook digests include both source and saved output bytes.

The full-shape replay used SHA-256 `ac5239308d00823cb253583375423783b9e987e2b26143944d1e1b3717eed636` for the text of `gpu_codes/preprocess_images_gpu.ipynb` cell `0 (1)` and `b22e5207e34f58e4aa724df9330b0c9071f4b5637e856676822fc437a625dec4` for `gpu_codes/ad_dithered_gpu.ipynb` cell `1 (2)`. Compute a cell digest over `''.join(notebook['cells'][index]['source']).encode()`.

| Scope under `CODES` | Files | SHA-256 of sorted file-digest lines |
| --- | ---: | --- |
| `gpu_codes` | 10 | `a1ec7189f7e795af1a3afd9c2b388e8a6d2755114f3171f88e70915a5cab7453` |
| `gpu_codes_Scheduler` | 20 | `409e57ced7e44e9ce6f7aaaa38b3cb2b8ca3cbde5749c6b62713bace0bc6b960` |
| `gpu_codes_w0` | 21 | `d58037492c8dbfc08b5bbaca0fc680830f4bcb3c66dd5332e48e7ef66760225c` |
| `w0_py` | 12 | `a9fa0544ce5b688f4a21a78eea83800edc7c785a88007838e0b34e212a719700` |
