# FEL 256 × 256 camera benchmarks

14 December 2026 · [Offline comparison](report.html) · [Measurements](summary.csv) · [Verified scores](comparison.json) · [Per-method comparisons with Phoebe](cross-site.json)

**Use GPU trust region for these prepared blocks.** It finished fastest on both cameras and matched all 28,958 CPU decisions about whether to retain one or multiple Gaussian components. On C5, two of those pixels changed between 3G and 5G. For another analysis of the same acquisition, reusing a verified preparation saves more time than further optimizing this fit, particularly on C5.

## Measurements

One measured process per solver and block on FEL, including interpreter startup, numerical work, refinement, logging and saving results. CPU fits used eight logical CPUs on a Ryzen 7 9700X. GPU fits used one RTX 4090 and four host CPUs. CPU and GPU solver jobs ran at different times. OpenPBS queue wait is excluded. No held-out or synthetic cohort is included in these timings.

| Solver | C4 seconds | C5 seconds | C4 / C5 speedup over CPU | C4 / C5 changes in final family vs CPU | C4 / C5 binary changes vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU trust region | 50.13 | 217.37 | 1.00× / 1.00× | 0 / 0 | 0 / 0 |
| GPU trust region | **6.48** | **6.71** | **7.74× / 32.38×** | 0 / 2 | 0 / 0 |
| GPU LM | 8.91 | 9.83 | 5.62× / 22.12× | 2 / 49 | 0 / 1 |
| Variable projection | 11.29 | 13.25 | 4.44× / 16.41× | 4 / 50 | 2 / 1 |
| Adaptive Adam | 25.95 | 35.28 | 1.93× / 6.16× | 0 / 105 | 0 / 1 |
| Fused Adam | 8.39 | 10.30 | 5.97× / 21.11× | 0 / 106 | 0 / 1 |

Every candidate received a final classification. On C5, LM and variable projection lowered selected-model weighted squared error by about 0.29% versus CPU. Both Adam methods raised it by about 0.29–0.30%. These are in-sample objective differences. The [earlier study](../../../codes/modular/solver_benchmark.md) separately assessed held-out prediction. A family label alone cannot establish the number of physical RTN states.

### Input cost

All methods used the same frozen preparation. A separate single-CPU measurement read only the required per-frame sections from FEL's first-quadrant FITS data, mapping through the crop headers in the original manifest order. The read includes writing and flushing the temporary frame-first uint16 stack. Preparation includes validation, centering, clipping, dithered Anderson–Darling (AD), histogramming and writing the archives. The AD column is part of preparation.

| Camera | Rows and columns, zero-based | Frames | Candidates | FITS read (s) | Preparation (s) | AD (s) | Estimated CPU / GPU trust region total (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 | 0–255 | 999 | 14,432 | 24.88 | 4.57 | 2.01 | 79.58 / 35.92 |
| C5 | 256–511 | 10,000 | 14,526 | 302.46 | 36.29 | 19.77 | 556.12 / 345.46 |

Adding each separately measured preparation and read once reduces the estimated GPU trust-region advantage to **2.22× on C4** and **1.61× on C5**. These sums omit scheduling, separate audit passes and any transfer between machines. They represent single observations on a shared filesystem. A short GPU replay overlapped part of the C5 read. The main six-solver comparisons exclude input I/O.

GPU utilization is the mean of device samples taken every 250 ms throughout the process, including startup and CPU work. Trust region averaged 7.5% and 7.0%, with peaks of 74% and 90% and observed memory peaks of 404 and 424 MiB on C4 and C5. Short bursts can fall between samples. Device memory includes the CUDA context. CPU grant percentages use user plus system CPU seconds divided by process wall seconds and assigned CPUs.

## Verification

- The [CUDA checks](gpu-checks.json) exercised the live trust-region and fused Adam kernels against SciPy and PyTorch. The [standalone replay](replay.json) reproduced all three trust-region numerical archives byte for byte on both cameras. It was excluded from the primary comparison.
- The [C4](c4/parity.json) and [C5](c5/parity.json) checks matched the original raw stack SHA-256 values, frame ordering, masks, coordinates, splits and every histogram value. The original byte-level preparation checks stopped on different NPZ hashes after writing the measurements. The independent array check found only AD statistic differences at 224 C4 and 122 C5 pixels. The largest absolute differences were 2.28 × 10⁻¹³ and 3.64 × 10⁻¹² or less. The follow-up check allows eight floating-point spacings at the frame count only for the AD statistic. It still requires exact masks and histogram values. The recorded `matches_reference` flags refer to archived bytes.
- The [verifier](../../../scripts/compare_fel_blocks.py) checked input and artifact digests, coordinate order, candidate coverage, model scores, selection decisions and trial outcomes for all 12 runs. All 24 sets of initial and refined labels matched their respective Phoebe solver at every coordinate. The complete numerical archive bytes differed across sites. Preserve the originals for exact recovery.
- The earlier [six-solver study](../../singular/solver-study-20261212/summary.csv) launched two processes per solver. This study runs both stages in one process and uses 256-row CPU refinement batches. The closest earlier comparison is the [composed A100 trust-region measurement](../analyzer-20261214/trf-check.json), with mean process times of 16.46 s and 17.01 s. Site, host and software differences prevent treating this as a GPU-only hardware comparison.

## Reproduce the measurements

The measured fitter revision is `a3b86f5`. The current checkout adds the analysis scripts. Each `<camera>/<method>/run.json` contains the exact recipe, implementation hashes, versions and numerical digests. The neighboring `timing.json` records process measurements, and `gpu.csv` retains the GPU samples without a header. Columns are model, driver, GPU utilization, memory-controller utilization, memory used and total in MiB, and power in watts.

Use a private configuration selected by `RTN_CONFIG`. Configure `REFERENCE` with the original `inputs/<camera>/{frames.jsonl,tile.json}` and `prepared/<camera>/` files, `C4_FITS` and `C5_FITS` with the matching acquisition directories, and a fresh `RESULTS_ROOT`. The retained FEL study uses `runs/fel-blocks-20261214/.config` relative to the checkout. Choose a new run directory before repeating. The Python 3.11.2 environment used NumPy 2.2.6, SciPy 1.15.3, Astropy 7.1.1 and threadpoolctl 3.8.0. GPU runs added PyTorch 2.7.0+cu126 with CUDA 12.6 and driver 595.71.05.

Run each stage from the repository root in an appropriate allocation after checking capacity. Cap native threads at one. Use the same frozen inputs for every method. On FEL, use separate CPU and GPU jobs. The historical CPU and GPU solver jobs used 268 and 143 seconds respectively. Allow additional time for slower filesystem conditions and startup.

```sh
# CPU grant with eight logical CPUs
python3 -m codes.modular.cluster exec --allocated cpu scripts.benchmark_blocks full cpu

# One GPU with four host CPUs
python3 -m codes.modular.cluster exec --allocated cuda scripts.benchmark_blocks full trf lm varpro fused adam

# Single CPU, after the solver jobs
python3 -m codes.modular.cluster exec --allocated cpu scripts.benchmark_screening screening
python3 -m codes.modular.cluster exec --allocated cpu scripts.benchmark_screening screening --check-only
root=$(python3 -m codes.modular.cluster get RESULTS_ROOT)
ref=$(python3 -m codes.modular.cluster get REFERENCE)
python3 -m codes.modular.cluster exec --allocated cpu scripts.compare_fel_blocks "$root/full" --reference "$ref" --output "$root/comparison.json"
python3 -m codes.modular.cluster exec --allocated cpu scripts.compare_block_labels export "$root/full" "$root/labels.zip"
```

For a single-method replay, supply the matching prepared directory and a fresh output to [the main script](../../../codes/modular/analyzer.md), with `--replay` pointing to the absolute receipt directory. For example, use the directory containing [this C5 trust-region receipt](c5/trf/run.json).

For a cross-site comparison, use [compare_block_labels](../../../scripts/compare_block_labels.py) in `compare` mode with the full earlier solver archive, the compact evidence directory and the private label export, in that order. Save its JSON output as `cross-site.json`. Keep the label ZIP and numerical arrays outside Git. To regenerate this report and CSV from the retained evidence run `python3 -m scripts.report_block_benchmark results/modular/fel-blocks-20261214` from the repository root. Check the original evidence with `shasum -a 256 -c checksums.sha256` inside this directory.
