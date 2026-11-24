# Graph Report - RTN  (2026-11-24)

## Corpus Check

- Source revision: `a72224a7a8f27130ae972a61afa70e113806a8a5`. Graph output files are excluded from the corpus.
- 24 files · ~31,585 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 196 nodes · 305 edges · 10 communities
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 18 edges (avg confidence: 0.91)
- Extraction used local tools and Codex. Per-file Codex token counts were unavailable.

## Community Hubs (Navigation)
- Paper and Bibliography
- Notebook Setup and Utilities
- C5 Gaussian Model Fitting
- C4 Gaussian Model Fitting
- C5 Analysis and Plotting
- Repository and RTN Physics
- C4 Normality Screening
- Published Detection Algorithm
- Dark Frame Preprocessing
- Iterative Fit Correction

## God Nodes (most connected - your core abstractions)
1. `Automatic Detection and Characterization of Random Telegraph Noise in sCMOS Sensors` - 28 edges
2. `C5 notebook · Code cell 1` - 25 edges
3. `C4 notebook · Code cell 1` - 22 edges
4. `C4 RTN analysis notebook` - 19 edges
5. `Bibliography and local source availability` - 19 edges
6. `C5 RTN analysis notebook` - 18 edges
7. `C4 notebook · Code cell 7` - 15 edges
8. `C5 notebook · Code cell 7` - 15 edges
9. `numpy` - 10 edges
10. `matplotlib.pyplot` - 10 edges

## Surprising Connections (you probably didn't know these)
- `Random Telegraph Noise Detection` --semantically_similar_to--> `Random Telegraph Noise`  [INFERRED] [semantically similar]
  README.md → papers/2505.24540.pdf
- `sCMOS Sensors` --semantically_similar_to--> `Scientific CMOS Image Sensors`  [INFERRED] [semantically similar]
  README.md → papers/2505.24540.pdf
- `Dithered Anderson-Darling Analysis` --semantically_similar_to--> `Dithered Anderson-Darling Analysis`  [INFERRED] [semantically similar]
  C4_RTN_analysis.ipynb → C5_RTN_analysis.ipynb
- `Gaussian 5 Symmetric Mixture` --semantically_similar_to--> `Gaussian 5 Symmetric Mixture`  [INFERRED] [semantically similar]
  C4_RTN_analysis.ipynb → C5_RTN_analysis.ipynb
- `Fit Gaussians and Compare Models` --semantically_similar_to--> `Fit Gaussians and Compare Models`  [INFERRED] [semantically similar]
  C4_RTN_analysis.ipynb → C5_RTN_analysis.ipynb

## Notebook imports

The graph records 59 import sites across both notebooks and resolves them to 19 external Python modules.

## Hyperedges (group relationships)
- **C4 Pixel Anomaly Analysis Workflow** — c4_rtn_analysis_notebook_image_preprocessing_pipeline, c4_rtn_analysis_notebook_dithered_anderson_darling_analysis, c4_rtn_analysis_notebook_fit_gaussians_compare, c4_rtn_analysis_notebook_iterative_model_refitting [EXTRACTED 1.00]
- **C5 Pixel Anomaly Analysis Workflow** — c5_rtn_analysis_notebook_image_preprocessing_pipeline, c5_rtn_analysis_notebook_dithered_anderson_darling_analysis, c5_rtn_analysis_notebook_fit_gaussians_compare, c5_rtn_analysis_notebook_iterative_model_refitting [EXTRACTED 1.00]
- **RTN Detection and Characterization Pipeline** — papers_2505_24540_sigma_clipping_preprocessing, papers_2505_24540_median_centering, papers_2505_24540_integer_data_dithering, papers_2505_24540_anderson_darling_normality_test, papers_2505_24540_gaussian_mixture_fitting, papers_2505_24540_sum_of_squared_errors_model_selection, papers_2505_24540_iterative_fit_correction [EXTRACTED 1.00]
- **RTN Physical Mechanism** — papers_2505_24540_random_telegraph_noise, papers_2505_24540_oxide_silicon_charge_traps, papers_2505_24540_discrete_pixel_output_jumps [EXTRACTED 1.00]
- **Two-Camera sCMOS Evaluation** — papers_2505_24540_scmos_image_sensors, papers_2505_24540_c4_16000ec, papers_2505_24540_c5a_100m [EXTRACTED 1.00]
- **Shared Camera Noise Modeling Pattern** — c4_rtn_analysis_notebook_normality_rejection_map, c4_rtn_analysis_notebook_sse_aic_bic_model_scoring, c4_rtn_analysis_notebook_covariance_error_thresholding, c5_rtn_analysis_notebook_normality_rejection_map, c5_rtn_analysis_notebook_sse_aic_bic_model_scoring, c5_rtn_analysis_notebook_covariance_error_thresholding [INFERRED 0.95]

## Communities (10 total, 0 thin omitted)

### Community 0 - "Paper and Bibliography"
Cohesion: 0.07
Nodes (40): 5.5 MP sensor at 100 frames/s, [1] Fowler et al. (2010). A 5.5Mpixel 100 frames/sec wide dynamic range low noise CMOS image sensor for scientific applications, Andor Neo and Marana sky-survey tests, [2] Karpov et al. (2020). Evaluation of scientific CMOS sensors for sky survey applications, Interface-state charge capture and emission, [3] Campbell et al. (2008). The origins of random telegraph noise in highly scaled SiON nMOSFETs, Defect-induced local electric field perturbations, [4] Vecchi, Pavan, and Puglisi (2023). Local electric field perturbations due to trapping mechanisms at defects: What random telegraph noise reveals (+32 more)

### Community 1 - "Notebook Setup and Utilities"
Cohesion: 0.11
Nodes (22): astropy.io, astropy.stats, C4 notebook · Code cell 1, highlight_pixels(), Function to create an image where specific pixels are highlighted in red.…, C5 notebook · Code cell 1, highlight_pixels(), median_stacking() (+14 more)

### Community 2 - "C5 Gaussian Model Fitting"
Cohesion: 0.11
Nodes (27): C5 notebook · Code cell 7, fit_gaussians_compare(), gaussian2_neg(), gaussian2_pos(), gaussian_1(), gaussian_3(), gaussian_5(), Fits 1,2,3,5-Gaussian models via curve_fit. Now, it tests all values in… (+19 more)

### Community 3 - "C4 Gaussian Model Fitting"
Cohesion: 0.11
Nodes (26): C4 notebook · Code cell 7, fit_gaussians_compare(), gaussian2_neg(), gaussian2_pos(), gaussian_1(), gaussian_3(), gaussian_5(), Fits 1,2,3,5-Gaussian models via curve_fit. It tests all values in shift_arr,… (+18 more)

### Community 4 - "C5 Analysis and Plotting"
Cohesion: 0.14
Nodes (23): C4 notebook · Code cell 14, C4 notebook · Code cell 15, C4 notebook · Code cell 17, C4 notebook · Code cell 18, C5 notebook · Code cell 5, C5 notebook · Code cell 9, C5 notebook · Code cell 11, C5 notebook · Code cell 12 (+15 more)

### Community 5 - "Repository and RTN Physics"
Cohesion: 0.14
Nodes (15): MIT License, Arda Özdoğru, Czech Technical University in Prague, Discrete Pixel Output Jumps, Oxide-Silicon Interface Charge Traps, Random Telegraph Noise, On-the-Fly or Real-Time RTN Calibration, RTN Post-Processing and Manufacturing Quality Metrics (+7 more)

### Community 6 - "C4 Normality Screening"
Cohesion: 0.20
Nodes (12): C4 notebook · Code cell 5, C4 notebook · Code cell 9, C4 notebook · Code cell 12, C4 notebook · Code cell 13, C4 notebook · Code cell 19, C4 notebook · Code cell 20, C4 notebook · Code cell 21, C4 RTN analysis notebook (+4 more)

### Community 7 - "Published Detection Algorithm"
Cohesion: 0.17
Nodes (12): Anderson-Darling Normality Test, Dark-Frame Series, Five-Gaussian Model, Gaussian-Mixture Pixel-Histogram Fitting, Uniform Dithering of Integer Pixel Data, Iterative Fit Correction, Pixel-Wise Median Centering, One-Gaussian Model (+4 more)

### Community 8 - "Dark Frame Preprocessing"
Cohesion: 0.32
Nodes (8): C4 notebook · Code cell 3, Crop Overscans, Image Preprocessing Pipeline, Per-Pixel Outlier Clipping and Median Centering, C5 notebook · Code cell 3, Image Preprocessing Pipeline, Median Stacking, Per-Pixel Outlier Clipping and Median Centering

### Community 9 - "Iterative Fit Correction"
Cohesion: 0.47
Nodes (6): C4 notebook · Code cell 10, Covariance Error Thresholding, Iterative Model Refitting, C5 notebook · Code cell 10, Covariance Error Thresholding, Iterative Model Refitting

## Knowledge Gaps
- **36 isolated node(s):** `C4 notebook · Code cell 12`, `C4 notebook · Code cell 13`, `C4 notebook · Code cell 19`, `C4 notebook · Code cell 20`, `C4 notebook · Code cell 21` (+31 more)
  These have ≤1 connection - possible missing edges or undocumented components.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `C4 RTN analysis notebook` connect `C4 Normality Screening` to `Paper and Bibliography`, `Notebook Setup and Utilities`, `C4 Gaussian Model Fitting`, `C5 Analysis and Plotting`, `Repository and RTN Physics`, `Dark Frame Preprocessing`, `Iterative Fit Correction`?**
  _High betweenness centrality (0.382) - this node is a cross-community bridge._
- **Why does `Automatic Detection and Characterization of Random Telegraph Noise in sCMOS Sensors` connect `Paper and Bibliography` to `C5 Analysis and Plotting`, `Repository and RTN Physics`, `C4 Normality Screening`, `Published Detection Algorithm`?**
  _High betweenness centrality (0.377) - this node is a cross-community bridge._
- **Why does `C5 RTN analysis notebook` connect `C5 Analysis and Plotting` to `Paper and Bibliography`, `Notebook Setup and Utilities`, `C5 Gaussian Model Fitting`, `Repository and RTN Physics`, `Dark Frame Preprocessing`, `Iterative Fit Correction`?**
  _High betweenness centrality (0.349) - this node is a cross-community bridge._
- **What connects `C4 notebook · Code cell 12`, `C4 notebook · Code cell 13`, `C4 notebook · Code cell 19` to the rest of the system?**
  _36 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Paper and Bibliography` be split into smaller, more focused modules?**
  _Cohesion score 0.07435897435897436 - nodes in this community are weakly interconnected._
- **Should `Notebook Setup and Utilities` be split into smaller, more focused modules?**
  _Cohesion score 0.10826210826210826 - nodes in this community are weakly interconnected._
- **Should `C5 Gaussian Model Fitting` be split into smaller, more focused modules?**
  _Cohesion score 0.10541310541310542 - nodes in this community are weakly interconnected._

## Bibliography coverage

All 17 citation edges link back to the numbered bibliography on page 12 of the parent PDF. Each edge also records the context of the in-text citation. The source table tracks the exact local copies. [Reference index](../paper%20references/README.md)

- [1] Citation and abstract summary. No public full text was retrieved.
- [2] Full arXiv author manuscript. The SPIE version has a different abstract.
- [3] Full conference paper
- [4] Full article text extracted to Markdown. Captions are included. Figure images are absent.
- [5] IOP preview PDF. Includes the front matter, Chapter 1, and consolidated references. Chapters 2–7 require access to the complete book.
- [6] Full publisher PDF
- [7] Full conference paper
- [8] Citation, abstract summary, and access links. The coauthor-uploaded full text is indexed online. The PDF could not be downloaded.
- [9] Full accepted manuscript
- [10] Full conference paper
- [11] Citation and publisher summary. The university record has no file.
- [12] Full conference paper
- [13] Repository record with its README and commit IDs. The bibliography gives an access date of 20 March 2025 without a commit ID.
- [14] Citation and summary. The author-uploaded full text is search-indexed. The PDF could not be downloaded.
- [15] Full proceedings paper, pp. 126–138
- [16] Full master's thesis. The bibliography lists it as a PhD thesis.
- [17] Full SciPy 1.15.2 API page · Version record. The bibliography cites the unversioned page. SciPy 1.15.2 was the stable release on the cited access date, 11 March 2025.
