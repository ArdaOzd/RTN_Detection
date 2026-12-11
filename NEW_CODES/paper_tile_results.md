# C4 and C5 paper-tile fit comparison

Both comparisons used 256 × 256 paper regions and the original frame manifests. The common Anderson–Darling screen retained 14,432 C4 pixels from 999 frames and 14,526 C5 pixels from 10,000 frames. All three methods fit 1G, 3G, and 5G on the common candidates and histogram grids. The archived paper C4 fit evaluated through 3G.

## Baseline fits

| Camera | Fitter | Final 1G | Final 3G | Final 5G | Fit wall time (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| C4 | CPU | 5,541 | 8,832 | 59 | 187.41 |
| C4 | `gpu_codes` | 5,550 | 8,822 | 60 | 297.45 |
| C4 | `gpu_codes_w0` | 5,546 | 8,828 | 58 | 401.98 |
| C5 | CPU | 3,542 | 8,662 | 2,322 | 695.37 |
| C5 | `gpu_codes` | 3,904 | 8,238 | 2,384 | 297.78 |
| C5 | `gpu_codes_w0` | 3,919 | 8,343 | 2,264 | 392.43 |

Baseline final labels agreed with the CPU on 14,422 of 14,432 and 14,426 of 14,432 C4 candidates for `gpu_codes` and `gpu_codes_w0`. The corresponding C5 agreements were 13,728 of 14,526 and 13,715 of 14,526. C5 baseline 5G covariance was rank-deficient for 2,342 CPU fits, 4,164 `gpu_codes` fits, and 5,956 `gpu_codes_w0` fits. All three methods retained fit parameters and flagged the unavailable covariance estimates.

## Frozen refinement

The second round used the [frozen policy](refinement_policy_v2.json) chosen on development trials. A residual seed had to lower the weighted starting objective by more than 1% or supply a recoverable missing solution. The 3G nested trial could also use a projected 5G pair under the policy's projection or unexplained-gain gate. Only a strictly better weighted fit could replace the incumbent, and the selection preserved an admissible incumbent when a better raw trial failed review.

| Camera | Fitter | Final 1G | Final 3G | Final 5G | Refinement wall time (s) | Combined fit wall time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C4 | CPU | 5,541 | 8,832 | 59 | 31.86 | 219.27 |
| C4 | `gpu_codes` | 5,541 | 8,832 | 59 | 121.43 | 418.88 |
| C4 | `gpu_codes_w0` | 5,541 | 8,833 | 58 | 154.50 | 556.48 |
| C5 | CPU | 3,541 | 8,655 | 2,330 | 38.05 | 733.42 |
| C5 | `gpu_codes` | 3,542 | 8,668 | 2,316 | 213.88 | 511.66 |
| C5 | `gpu_codes_w0` | 3,548 | 8,728 | 2,250 | 440.49 | 832.92 |

The refined `gpu_codes` labels match the CPU on all 14,432 C4 candidates. `gpu_codes_w0` differs at sensor row 81, column 198. There the CPU's 5G score was 70.157 and its 3G score was 70.312. The `gpu_codes_w0` scores were 79.470 for 5G and 70.312 for 3G. The discrepancy was already present before covariance review.

The refined C5 labels agreed with their round-two CPU reference on 14,421 candidates for `gpu_codes` and 14,393 for `gpu_codes_w0`. The timings sum the measured fit and refinement processes. CPU runs used eight assigned CPUs. Each GPU run used four assigned CPUs and one A100.

## Accuracy evidence

| Camera | Fitter | Held-out pixels | Baseline held-out weighted SSE | Refined held-out weighted SSE | Triggered wins / losses at a 1% margin |
| --- | --- | ---: | ---: | ---: | ---: |
| C4 | CPU | 2,892 | 89,117.88 | 89,117.88 | 0 / 0 |
| C4 | `gpu_codes` | 2,892 | 89,139.81 | 89,137.37 | 1 / 0 |
| C4 | `gpu_codes_w0` | 2,892 | 89,140.26 | 89,137.73 | 1 / 0 |
| C5 | CPU | 2,853 | 113,128.06 | 112,945.44 | 10 / 3 |
| C5 | `gpu_codes` | 2,853 | 115,720.60 | 112,905.97 | 112 / 21 |
| C5 | `gpu_codes_w0` | 2,853 | 113,780.43 | 113,178.86 | 100 / 35 |

Held-out scores used the selected final family on withheld frames at separately held-out pixel coordinates. They are conditional on the common screening, clipping, and histogram grid prepared from the complete acquisition. The temporal analysis used distinct exposure times from both FITS manifests to reconstruct chronological order.

Each GPU changed two final labels in the C4 controls. Exact-family recovery and true and false RTN detection counts stayed the same for all three methods. In the 216 C5 known-state controls, CPU gained two exact-family recoveries. Each GPU gained nine exact-family recoveries and added five false RTN detections. `gpu_codes_w0` also gained one true RTN detection. The C5 control evidence supports improved family recovery, with a false-positive cost for both GPU variants.

## Verification and retention

Independent checks covered all six baseline paper-tile runs, plus the full-tile, held-out, and synthetic-control refinement cohorts for each camera and fitter. The checks bound each run to the original preparation and frozen refinement policy, reconstructed fitted scores and covariance samples, and replayed the sparse trial choices. Five direct source FITS tile samples per camera agreed with each ordered raw stack.

The verified C4 and C5 gzip tile archives on Phoebe occupy 50,225,777 and 441,783,061 bytes. The packed retention check reverified each complete decoded SHA-256 before retiring its duplicate unpacked NumPy file.

The [interactive report](results/report.html) links the numeric records, per-pixel fit alternatives, and verification outputs. The [replay guide](paper_tile_replay.md) describes the local and Phoebe copies, and the [artifact manifest](results/result-manifest.json) records their sizes and digests.
