# Conference paper figure and code provenance

Audited on 2026-12-10, *Automatic detection and characterization of random telegraph noise in sCMOS sensors*, Proc. SPIE 13527, 135270V, May 23, 2025. The comparison used the user-supplied `CMOS_conference.zip`, the tracked arXiv v2 PDF, Git history, and the project files on Phoebe. [SPIE publication record](https://doi.org/10.1117/12.3056499) · [Tracked arXiv v2 PDF](../papers/2505.24540.pdf)

The ZIP's `main.tex` calls 26 PDF assets across 13 numbered figures. The clean TeX Live build produced 12 pages and included all 26 assets. Every decoded figure content stream matched its embedded form in both the fresh build and arXiv v2. At 84 dpi, pages 2–12 were pixel-identical and page 1 differed only in the arXiv margin stamp. The assets for Figures 1–4 and 9–11 have creation dates after the May 23 proceedings release. The typeset publisher PDF was unavailable through the checked public links. [arXiv version record](https://arxiv.org/abs/2505.24540v2)

For typesetting, keep the ZIP with `main.tex`, `spie.cls`, `spiebib.bst`, `report.bib`, and the 26 figure PDFs. Its SHA-256 is `eadd0738144ec2da4cfe49a94456691b22b5037e2b2c9181c207fc5bf0ffb7e3`. To reproduce the analysis, keep Git commit `226d6c8`, the Phoebe-specific plot notebooks, and the two dark-frame sequences listed below.

## Figure inventory

Line numbers refer to `main.tex` in the ZIP. For Figures 5 and 6, the PDF names and pixel coordinates run left to right in each row. The coordinates come from the panel titles and use zero-based row, column order inside the 256 × 256 region. Notebook cell numbers are one-based and include Markdown cells. The historical Git snapshot is `226d6c8`, the March 24, 2025 commit that added both analysis notebooks to the cited repository. The repository holds the arXiv PDF and notebook source and outputs. The paper's separate figure PDFs are in the ZIP. [Original notebook commit](https://github.com/ArdaOzd/RTN_Detection/commit/226d6c8cdb32ee569c40f71bf0192add687416eb) · [C4 analysis notebook](../notebooks/C4_RTN_analysis.ipynb) · [C5 analysis notebook](../notebooks/C5_RTN_analysis.ipynb)

| Figure and purpose | ZIP PDF and TeX line | Producer and input evidence | Phoebe export |
| --- | --- | --- | --- |
| 1. RTN and normal pixel histograms for C4 and C5 | `hist_c4_c5.pdf`, 58 | `c4/promising/hists_for_paper.ipynb` cell 4. C4 is left and C5 is right, with RTN on top. In region-relative row, column order, the C4 RTN and normal pixels are `(34,162)` and `(34,163)`, and the C5 pixels are `(0,140)` and `(0,141)`. | Exact bytes in `c4/promising/`. |
| 2. Detection flowchart | `RTN_process.pdf`, 150 | Diagram of FITS preprocessing, AD screening, Gaussian fits, and iterative correction. PDF metadata and the `/pgfprgb` color space identify a separate LaTeX/PGF export. The source PDF's text stream contains an old Figure 1 caption. The compiled paper labels it Figure 2. | No separate export or editable source located. The ZIP preserves the vector PDF. |
| 3. Effect of dithering on Anderson–Darling (AD) statistics | `ad_dither.pdf`, 177 | `c4/promising/global_ad_uint.ipynb` cell 21. It tests synthetic normal draws with a 4.5 ADU standard deviation at 100 sample sizes from 10 to 1,000,000. The three series use the original, integer-rounded, and rounded plus uniform-dithered samples. The original draws and RNG state are unverified. | Exact bytes in `c4/promising/`. |
| 4. Two C5 candidate pixels for the five-Gaussian model | `c5_hist_scatter.pdf`, 199 | `c4/promising/hists_for_paper.ipynb` cell 5. Each column has a histogram above an ADU-versus-frame-index trace. The pixels are `(5,226)` and `(123,115)` inside the C5 region. The archived figure has 9,999 markers per trace. | Exact bytes in `c4/promising/`. |
| 5, top row. C4 1G fits | `c4_fit_1g_1.pdf`, `c4_fit_1g_2.pdf`, `c4_fit_1g_3.pdf`, 222–224 | Historical C4 cell 17 uses final `all_results` and the centered traces. Published pixels `(53,156)`, `(69,143)`, `(152,225)`. | Same-named exports in `c4/promising/plots/` plot different results. |
| 5, bottom row. C4 3G fits | `c4_fit_3g_1.pdf`, `c4_fit_3g_2.pdf`, `c4_fit_3g_3.pdf`, 225–227 | Same C4 writer. Published pixels `(60,55)`, `(156,99)`, `(67,113)`. | Same-named exports in `c4/promising/plots/` plot different results. |
| 6, top row. C5 1G fits | `c5_fit_1g_1.pdf`, `c5_fit_1g_2.pdf`, `c5_fit_1g_3.pdf`, 249–251 | Phoebe IPython session 774, cells 184–194, preserved the matching export code. Published pixels `(181,133)`, `(131,210)`, `(147,117)`. | Same-named variants in `c4/promising/plots/` and `c4/promising/plots/savefig_1/` plot different results. |
| 6, middle row. C5 3G fits | `c5_fit_3g_1.pdf`, `c5_fit_3g_2.pdf`, `c5_fit_3g_3.pdf`, 252–254 | Same C5 export workflow. Published pixels `(179,72)`, `(145,38)`, `(159,243)`. | Same-named variants in `c4/promising/plots/` and its `savefig_1/` and `savefig_2/` subdirectories plot different results. |
| 6, bottom row. C5 5G fits | `c5_fit_5g_1.pdf`, `c5_fit_5g_2.pdf`, `c5_fit_5g_3.pdf`, 255–257 | Same C5 export workflow. Published pixels `(139,196)`, `(106,142)`, `(127,93)`. | Panel 3 matches `c4/promising/plots/savefig_1/c5_fit_5g_1.pdf` after PDF timestamp normalization. The available copies for panels 1 and 2 differ. |
| 7. C4 fitted widths and pixel RMS | `c4_fit_std_hist.pdf`, 281 | Historical C4 cell 14 writes the width scatter and stacked histogram from `pixel_rms` and the corrected fits summarized in cell 13. | Exact bytes in `c4/promising/plots/`. |
| 8. C5 fitted widths and pixel RMS | `c5_fit_std_hist.pdf`, 290 | Historical C5 cell 14 writes both panels from `pixel_rms` and the corrected fits summarized in cell 11. | Matches `c4/promising/plots/c5_pixel_rms_hist_overlay_stacked.pdf` after PDF timestamp normalization. |
| 9. C4 3G sidelobe weights and mean shifts | `c4_scatter_3g_weight_plots.pdf`, 318 | Historical C4 cell 15 uses the corrected 3G parameter array in `accum`. Left plots mean shift against weight. Right compares left and right sidelobe weights. | Exact bytes in `c4/promising/plots/`. |
| 10. C5 3G sidelobe weights and mean shifts | `c5_scatter_3g_weight_plots.pdf`, 326 | Historical C5 cell 12 uses the corrected 3G parameter array in `accum` for the same two panel types. | Exact bytes in `c4/promising/plots/`. |
| 11. C5 5G inner and outer sidelobes | `c5_scatter_5g_weight_plots.pdf`, 334 | Historical C5 cell 13 uses the corrected 5G parameter array in `accum` for the same two panel types, with inner sidelobes on top and outer sidelobes below. | Exact bytes in `c4/promising/plots/`. |
| 12. C4 empirical fit distribution and intervals | `combined_c4_gaussian_fit_empirical.pdf`, 347 | Historical C4 cell 16 plots the 1G and 3G median fits and 95%, 90%, 68%, and 34% empirical bands from the corrected `accum` arrays. | The same basename under `c4/promising/plots/` has different plotted content. |
| 13. C5 empirical fit distribution and intervals | `combined_c5_gaussian_fit_empirical.pdf`, 357 | Historical C5 cell 15 plots the 1G, 3G, and 5G median fits and the same empirical bands from the corrected `accum` arrays. | The same basename under `c4/promising/plots/` has the same layout and labels, with different plotted paths. It matches 37 of 38 decoded streams. |

Historical C4 cell 17 samples three pixels per model at random. All six saved Git displays use different pixels from the six published C4 examples. Historical C5 cell 16 contains a preview without a PDF writer. The recovered C5 history code supplies that writer. Use the tabulated coordinates to select the published examples when replaying either code path. [Recovered C5 fit-panel exporter](#recovered-c5-fit-panel-exporter)

The Phoebe comparison found seven standalone byte-identical PDFs and two renamed files whose bytes match after normalizing only `CreationDate` and `ModDate`. It compared decoded drawing streams across 47 PDFs. The visual pass covered the 45 science PDFs, 13 EPS files, and 64 of 69 science PNGs. The five PNGs skipped at decoder limits each had a same-stem EPS included in the visual pass. The ZIP is the verified source for the full set.

## Acquisitions and reported counts

`main.tex` Table 1 at lines 81–117 lists hardware specifications. Table 2 at lines 120–135 gives the dark-frame acquisition settings. Both tables are written in LaTeX. The analysis uses 65,536 pixels per camera in a 256 × 256 region. The fitted-model counts appear in the results prose at lines 296–309.

| Measurement | C4 manuscript | C4 saved Git run | C5 manuscript | C5 saved Git run |
| --- | ---: | ---: | ---: | ---: |
| Dark frames | 1,000 | 999 | 10,000 | 10,000 |
| AD rejects | 14,432 | 14,432 | 14,530 | 14,559 |
| Final 1G | 12,505 by subtraction | 12,505 | 10,484 by subtraction | No saved count |
| Final 3G | 1,927 | 1,927 | 3,340 | 3,340 |
| Final 5G | Outside the C4 model set | Outside the C4 model set | 706 | 706 |

The frame shapes come from cell 3, and the AD reject counts come from cell 9. C4 cell 10 prints the final 1G and 3G counts after iterative correction. The notebook truncated the C5 cell 10 output, and cells 12 and 13 print the final 3G and 5G totals. The tracked notebooks retain these historical outputs. The paper's C5 AD count is 29 lower than the saved run. The reason is unverified. [C4 saved results](../notebooks/C4_RTN_analysis.ipynb) · [C5 saved results](../notebooks/C5_RTN_analysis.ipynb)

The archived Figures 7 and 8 independently confirm the manuscript's final fit totals. The plot code draws one marker per fitted pixel in the left scatter, and the PDF drawing operations contain 12,505 and 1,927 C4 markers and 10,484, 3,340, and 706 C5 markers in the respective 1G, 3G, and 5G colors. C5's plotted total is 14,530, of which 4,046, or 6.17% of the tested region, are multi-Gaussian fits. Line 310 describes the percentage as below 5% for both sensors.

The historical C4 notebook selects `c4/img/2024_03_28/dark_0.01/20240328_152543/` at 0.01 s and −10 °C and takes zero-based rows and columns `0:256` after overscan removal. C5 selects `c4/img_c5/20241223_034059/` at 5 s and −20 °C and takes rows and columns `256:512` from FITS HDU 1. These are native image coordinates before any registered crop is applied. The notebooks load the individual frames inside those directories. [Phoebe camera inventory](phoebe-camera-inventory.md)

The separate notebook for Figures 1 and 4 uses the first 999 C4 frames and 9,999 C5 frames from unsorted glob results. Its checkpoint preserves those stack shapes and source for the loads. Both loads mask outliers using the per-pixel median and sample standard deviation from Equation (1). Re-reading both C4 example pixels across all 999 frames reproduced both C4 histograms exactly. For each of the two C5 traces in Figure 4, the first 32 samples' relative ADU changes matched the archived vector coordinates in Phoebe's current glob order. Both traces failed the same check in lexicographic order. The rest of the C5 time axis remains unverified. Record the current list order before transferring the acquisitions.

Both historical notebooks load and center the FITS traces in cell 3, compute the dithered AD statistic in cell 5, define histogram-based Gaussian fitting in cell 7, select AD rejects in cell 9, and run and correct the fits in cell 10. The dither affects only the screening statistic. The code uses weighted SciPy `curve_fit` on per-ADU histogram densities and compares the resulting fits by unweighted sum of squared errors. The correction tests fitted parameter errors and refits rejected models with fewer components.

The historical C4 analysis notebook clips with a shared width from the median per-pixel standard deviation. Equation (1), the examples notebook, and the current C4 implementation use each pixel's sample standard deviation. Historical archives and the current pipeline need separate run records. The newer FEL benchmark used a different, 0.1 s C4 acquisition and only the first 1,000 C5 frames. [CPU analysis guide](rtn-cpu-analysis.md) · [FEL benchmark workload](rtn-fel-cpu-benchmark.md#workload)

## Phoebe notebook versions

The saved notebooks show multiple analysis runs. A matching export statement identifies the code path for a figure. Saved outputs establish the values that the notebook preserved. The paper cites the public `RTN_Detection` repository. The separate `c4` repository on Phoebe has 36 referenced commits ending in October 2024. Its tracked `RTN_calc.ipynb` and `RTN_calc_3gmm.ipynb` are earlier RTN workflows. The 2025 export evidence comes from the live Phoebe files and the public notebook commit. [Cited repository](https://github.com/ArdaOzd/RTN_Detection)

| Phoebe notebook | Saved values | Manuscript evidence |
| --- | --- | --- |
| `c4/promising/C4_RTN_analysis.ipynb` | 14,460 AD rejects, 12,510 final 1G, and 1,950 final 3G. | Shares core analysis cells with the historical Git notebook. The saved counts differ from the paper. |
| `CODES/C4_RTN_analysis_new_version.ipynb` | 12,987 AD rejects in cell 3 and 1,927 3G in cell 10. | Cells 9–12 preserve the same embedded displays as the Git writers for Figures 7, 9, 12, and 5. The sources match exactly for Figures 7, 9, and 5. |
| `CODES/C4_RTN_analysis.ipynb` | 12,953 AD rejects and 1,697 final 3G. | An alternate saved C4 run. |
| `c4/promising/C5_RTN_analysis.ipynb` | 14,564 AD rejects, 10,518 final 1G, 3,340 final 3G, and 706 final 5G. | Its refit output preserves both 3G and 5G manuscript counts and a different 1G result. |
| `CODES/C5_RTN_analysis.ipynb` | 14,559 AD rejects, 3,340 final 3G, and 706 final 5G. | Cells 12–15 repeat the Git run's saved counts and contain the plot writers for Figures 10, 11, 8, and 13 with byte-identical embedded displays. |

## Preservation priorities

| Priority for this paper | Files and evidence |
| --- | --- |
| Manuscript and exact figures | Keep `CMOS_conference.zip` with its TeX source, bibliography, SPIE class and style, and all 26 figures. The embedded plots in the tracked PDF provide a second record of the active figures. |
| Main result reproduction | Keep the C4 and C5 paper notebooks and the original frame sequences listed above. Cells 3–10 define the path to the fitted counts, and the later cells generate the main figures. |
| Figure-specific sources | Keep the examples and dither notebooks under `c4/promising/`. The matching plot files alone preserve the published graphics, and those notebooks explain how the inputs turn into Figures 1, 3, and 4. |
| Maintained reproduction path | The current notebooks use the shared `rtn/data.py`, `rtn/screen.py`, `rtn/models.py`, `rtn/fit.py`, `rtn/runtime.py`, and `rtn/plots.py` modules. `rtn/stream.py` and `rtn/__main__.py` provide the newer headless workflow. These files support verification and reuse today. The original paper notebooks at `226d6c8` contain the method directly. |
| Supplementary plots | Historical C4 cell 18 and C5 cell 18 export per-model PNG and EPS histograms such as `c4_hist_model_3g.png` and `c5_hist_model_5g.eps`. C5 cell 17 exports standalone weight diagnostics such as `c5_scatter_3g_weight_vs_meanshift.pdf` and `c5_scatter_5g_inner_outer_lr_weight.pdf`. None of these filenames is a `main.tex` input. |
| Separate scientific workflows | The paper notebooks read FITS directly. The bias and dark-current covariance workflow under `c4/BIAS_DC` and the older scikit-learn GMM workflow under `c4/RTN/` each have their own fitted results. The latter includes 19 retained `.npz` files totaling 19,789,809,551 bytes. The archived results are valuable to those workflows and could be omitted from a manuscript-only copy. [NumPy reconstruction](phoebe-numpy-reconstruction.md) |
| `PAPER/` | The inspected visible subtree contains 27 notebooks and one Python script under `dark_rtn_low_light_check/`, `dark_rtn_state_detection/`, `linear_codes/`, and `linear_codes_PCA/`. `light_img/` holds 6,047 FITS files. The audit found no manuscript sources, figure files, or office or archive containers by extension or file signature. The paper's confirmed FITS inputs live in the two acquisition directories below. |

Large files that can stay with their own workflows during a paper-only transfer include the following.

| Phoebe file | Logical bytes | Role |
| --- | ---: | --- |
| `c4/RTN/pixel_analysis.log` | 2,208,306,508 | Fit errors, progress, and totals from `c4/RTN/RTN_calc_3gmm_BIG.ipynb` cell 2. The scanned paper producers have no input reference to this log. |
| `c4/RTN/RTN_calc_3gmm_DIFF.ipynb` | 411,312,112 | A scikit-learn `GaussianMixture` experiment. The paper fits histogram densities with SciPy `curve_fit`. |
| `c4/BIAS_DC/BIAS_DC_mad3med.ipynb` | 530,584,162 | Bias and dark-current fits against multiple exposures using mean and standard-deviation FITS, with covariance output. |
| `c4/BIAS_DC/BIAS_DC-Copy1.ipynb` | 412,624,609 | Bias, dark-current, and residual FITS from weighted fits under `dark_hot_weights/` and `dark_hot_multiple/`. |
| `c4/BIAS_DC/BIAS_DC_mad3med-sigma_false.ipynb` | 313,235,018 | A related calibration analysis with temporal median-filtered FITS and alternative covariance fits. |

The other characterization directories `c4/mean_vs_std/`, `c4/time_char/`, `c4/temp_dependence/`, and `c4/cosmic_decay/` have no input or export dependency in the traced paper code. The priorities in this report apply to a copy for this paper. [Covariance recovery record](phoebe-numpy-reconstruction.md)

## Phoebe files for a paper-only transfer

Path references are relative to the project inventory root on Phoebe.

| Purpose | Path | Verified size or coverage |
| --- | --- | ---: |
| Figures 1 and 4 | `c4/promising/hists_for_paper.ipynb` | 1,027,292 bytes |
| Figure 3 | `c4/promising/global_ad_uint.ipynb` | 8,274,389 bytes |
| C4 historical figure writer variant | `CODES/C4_RTN_analysis_new_version.ipynb` | 1,905,285 bytes |
| C5 historical figure writer variant | `CODES/C5_RTN_analysis.ipynb` | 3,522,407 bytes |
| C5 complete saved refit output | `c4/promising/C5_RTN_analysis.ipynb` | 3,421,482 bytes |
| C5 Figure 6 writer | Recovered Phoebe IPython cell below | Historical plot code with no notebook exporter copy found |
| C4 source frames | `c4/img/2024_03_28/dark_0.01/20240328_152543/` | 999 `.fits`, 11,007,999,360 bytes |
| C5 source frames | `c4/img_c5/20241223_034059/` | 10,000 `.fits`, 603,358,090,560 bytes |

The 1,745,038-byte ZIP, two historical Git notebook blobs (1,901,407 bytes for C4 and 3,522,549 for C5), and the two Phoebe figure notebooks total 16,470,675 bytes. The recovered C5 writer is included below. The three Phoebe analysis variants in the table are useful for tracing saved runs and add 8,849,174 bytes.

The two acquisitions total 614,366,089,920 bytes of full FITS files. Keep them if you need to repeat the image analysis. Existing registered crops can support a new run with the same spatial regions. Full-frame archives also preserve metadata and pixels outside those regions. [Phoebe camera inventory](phoebe-camera-inventory.md) · [Using registered crops](rtn-cpu-analysis.md)

The preservation priorities apply to this manuscript. Files outside the scanned project trees have unknown provenance.

## Recovered C5 fit-panel exporter

Phoebe IPython session 774 recorded identical source in input cells 184–194. The archived input source has SHA-256 `206d0e2bdc79336b98ab400e0a03d80630b95c39f90e9a9019031016420cb659`. The recovered code below preserves its behavior. It reads the stored pixel coordinates, the corresponding FITS trace, and the fit parameters for each sampled result. The cells contain no local RNG seed. The exact execution and random draw that produced the nine published panels are unknown. Later cells 196–198 and 205 pin the trace to pixel `(59,59)` and cannot explain the published set.

Run the cell after historical C5 analysis cell 10 has built `all_results` and `images`. Create `plots/` in the working directory first. The cell can also emit 2G panels when those results are present. Figure 6 includes only 1G, 3G, and 5G. Synthetic inputs verified the expected PDF names, titles, and pixel coordinates. [Original C5 notebook](https://github.com/ArdaOzd/RTN_Detection/blob/226d6c8cdb32ee569c40f71bf0192add687416eb/C5_RTN_analysis.ipynb)

```python
import random
import numpy as np
import matplotlib.pyplot as plt


models_to_plot = ["1g", "2g", "3g", "5g"]

for model in models_to_plot:

    results_model = [res for res in all_results if res["best_model"] == model]
    if len(results_model) == 0:
        continue

    n_samples = min(3, len(results_model))
    selected_results = random.sample(results_model, n_samples)
    count = 1
    for res in selected_results:

        y, x = res["idx"]
        data = images[:, y, x]


        data_min, data_max = np.min(data), np.max(data)
        bins = np.arange(data_min - 0.5, data_max + 0.5, 1.0)
        if len(bins) < 2:
            bins = np.linspace(data_min, data_max, 20)




        plt.figure(figsize=(8, 8))


        plt.hist(data, bins=bins, density=True, alpha=0.6, color='blue', edgecolor='black')
        x_fine = np.linspace(data_min, data_max, 1000)

        popt_best, pcov_best, sse_best, _, _, best_gauss_func = res[model]
        y_best = best_gauss_func(x_fine, *popt_best)

        y_best = y_best / (np.mean(np.diff(x_fine)))
        err = np.sqrt(np.diag(pcov_best))

        params_str = ";\n ".join([f"p{i}: {p:.4f}±{e:.4f}" for i, (p, e) in enumerate(zip(popt_best, err))])
        label_text = f"Model: {model.upper()}\nSSE: {sse_best:.4f}\n{params_str}"
        plt.plot(x_fine, y_best, 'r-', lw=4, label=label_text)
        plt.ylabel("Density", fontsize=16)
        plt.title(f"C5 Histogram with Best Fit Model {model.upper()}, px: ({y}, {x})", fontsize=18)
        plt.legend(fontsize=14)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig(f"plots/c5_fit_{model}_{count}.pdf", format="pdf", bbox_inches='tight')
        plt.show()
        count += 1
```
