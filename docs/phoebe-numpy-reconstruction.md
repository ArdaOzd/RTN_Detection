# Phoebe NumPy reconstruction

On 2026-12-10, the Phoebe scan found 23 legacy RTN `.npz` archives and 186 covariance `.npy` files across the two project trees examined. The cleanup removed 190 NumPy files after verifying exact reconstruction by SHA-256. These comprised all 186 covariance arrays and four archive copies. The removed paths totaled 72,401,072,476 logical bytes and occupied 72,401,145,344 allocated bytes. The 19 unique RTN archives remain on Phoebe.

Slurm job `3346446` confirmed that the 19 `.npz` archives account for all remaining NumPy files in scope. Code and results, including the archives, totaled 26,007,539,087 logical bytes. Adding other archive formats and unclassified files brought the total to 26,107,064,912 bytes. The FITS inventory remained at 229,665 entries and 5,127,189,733,440 logical bytes, including all 217 source pairs. The job checked the four installed recovery packages and the source FITS fingerprint files.

## Run from the Phoebe recovery folder

Phoebe has an owner-private `numpy_recovery_2026-12-10` directory in the account home. Change into the directory for your recipe, then run its command below. The package directories preserve the `docs` and `scripts` layout used in the commands.

| Recipe | Directory inside `numpy_recovery_2026-12-10` |
| --- | --- |
| Restore the four archive copies | `.` |
| Verify the retained covariance FITS | `.` |
| Recompute 128 × 128 covariance arrays | `small-covariance-688b246` |
| Recompute full-frame mean and median covariance arrays | `global-covariance-b7dfaa5` |
| Recompute full-frame SciPy covariance arrays | `full-curve-covariance-c73ad30` |

## Restore the four archive copies

The [archive manifest](phoebe-numpy-reconstruction.tsv) records each path, its retained source, size, and expected SHA-256. The four paths total 5,796,549,724 logical bytes.

Phoebe Slurm job `3346293` read both files in each pair through EOF and verified matching size and SHA-256. The retained files are in `c4/RTN/RTN_res/`. The matching copies are in `c4/RTN/gmm3_1_sph/` and `c4/RTN/gmm3_1_sph_big/`. The restore script copies the retained bytes and checks the manifest before publishing a new file. It also checks the digest of any existing output.

Slurm job `3346299` restored all four files to isolated scratch and independently matched their SHA-256 digests to the originals. Running the script again verified all four existing outputs. The extra and retained files each had distinct inodes, and each extra file had one hard link.

Slurm job `3346333` removed the four archive copies. It verified that the four paths were absent and that the four retained archives still matched the manifest. The removed copies occupied 5,796,551,168 allocated bytes.

Run the [restore script](../scripts/restore_phoebe_numpy.py) with Python 3.11 or later from the RTN checkout. Set `RTN_PHOEBE_ROOT` to the parent of `c4` on Phoebe and `RTN_RESTORE_ROOT` to the destination parent. Use the same root for both variables to restore the original paths, or use a scratch destination to test the restore.

```sh
: "${RTN_PHOEBE_ROOT:?Set to the parent of c4 on Phoebe}"
: "${RTN_RESTORE_ROOT:?Set to the destination parent}"
python3 scripts/restore_phoebe_numpy.py \
  --source-root "$RTN_PHOEBE_ROOT" \
  --output-root "$RTN_RESTORE_ROOT"
```

## Legacy RTN archives retained on Phoebe

The 19 unique RTN archives remain on Phoebe. Eighteen store estimators with `random_state=None`, and their original global random state is unknown. Changing the global seed changed 31 of 32 tested three-component fits using real input data.

The remaining archive, `c4/RTN/2D_gmm/gmm_2D.npz`, stores a fixed seed of 42. Slurm job `3346362` replayed `RTN_2D_3gmm_FOLDERS.ipynb` code cell 2 on all 262,144 pixels and 999 frames with scikit-learn 1.5.0. The archive and both members, `gmms.npy` and `gmm_aic.npy`, differed from the originals by SHA-256. The measured AIC relative error was about `2.92e-13`.

Slurm job `3346445` checked all 19 retained archives, totaling 19,789,809,551 bytes. It matched the 222 member streams, their order, and their headers to the initial recorded inventory. It also matched the four whole-archive hashes captured for the retained copies.

## Verify the retained covariance FITS

Slurm job `3346391` hashed all 434 retained files in `dark_hot_mean` and `dark_hot_std`. The [source FITS manifest](phoebe-covariance-source-fits.jsonl) records the size and SHA-256 of each file and a SHA-256 of its role directory and basename. Rows follow lexical filename order within each role, with the mean files first. The footer records the digest of all rows. Use the [input verifier](../scripts/verify_phoebe_covariance_inputs.py) in a Phoebe compute allocation to compare the current files with the manifest. The check reads 58,253,771,520 bytes of retained FITS data.

```sh
: "${RTN_PHOEBE_ROOT:?Set to the parent of c4 on Phoebe}"
python3 scripts/verify_phoebe_covariance_inputs.py \
	--bias-dc "$RTN_PHOEBE_ROOT/c4/BIAS_DC"
```

## Recompute the 128 × 128 covariance arrays

The [covariance manifest](phoebe-covariance-reconstruction.sha256) lists 62 files under `c4/BIAS_DC/std3med_data/std3med_fits`. The two families `fits_curvefit_sigma_false` and `fits_with_pix_std` each contain `cov_b000.npy` through `cov_b030.npy`. Each file is 524,416 bytes. The replay matched the complete serialized `.npy` bytes for every batch, including shape `(2, 2, 16384)` and little-endian `float64` values. Slurm job `3346337` ran the standalone script into scratch and independently matched all 62 output files with `sha256sum --strict -c`.

Slurm job `3346374` repeated the rebuild and hash check before removing the 62 original paths. It verified that those paths were absent and that the 217 FITS pairs, notebook source, and installed recipe remained available. The removed files occupied 32,537,600 allocated bytes.

Keep the 217 FITS pairs in `dark_hot_mean` and `dark_hot_std` under `std3med_fits`. The [covariance recovery script](../scripts/recover_small_covariance.py) sorts the pairs by filename, takes the crop `[2000:2128, 2000:2128]`, and fits seven exposures per batch. It reproduces `BIAS_DC_mad3med-sigma_false.ipynb` code cell 3 for the weighted polynomial fit and code cell 8 with `absolute_sigma=False` for the SciPy fit, using zero-based cell indices. Each output must match the manifest digest before the script publishes it.

Use the tested Phoebe environment with Python 3.11.7, NumPy 1.26.4, SciPy 1.13.0, and Astropy 6.0.1. Set `RTN_COVARIANCE_ROOT` to a scratch directory to test a restore. To restore the original paths, set it to `"$RTN_PHOEBE_ROOT/c4/BIAS_DC/std3med_data/std3med_fits"`. Use `--verify-only` in place of `--output` and its argument to compare hashes without writing files.

```sh
: "${RTN_PHOEBE_ROOT:?Set to the parent of c4 on Phoebe}"
: "${RTN_COVARIANCE_ROOT:?Set to the covariance destination parent}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 scripts/recover_small_covariance.py \
	--bias-dc "$RTN_PHOEBE_ROOT/c4/BIAS_DC" \
	--manifest docs/phoebe-covariance-reconstruction.sha256 \
	--output "$RTN_COVARIANCE_ROOT"
```

## Recompute the full-frame mean and median covariance arrays

The [full-frame manifest](phoebe-global-covariance-reconstruction.sha256) lists `cov_b000.npy` through `cov_b030.npy` in each of `fits_with_mean_std` and `fits_with_med_std` under `c4/BIAS_DC/std3med_data/std3med_fits`. Each file is 536,871,040 bytes and stores a C-contiguous, little-endian `float64` array of shape `(2, 2, 16777216)`. The 62 files total 33,286,004,480 logical bytes.

The [full-frame recovery script](../scripts/recover_global_covariance.py) uses the same 217 FITS pairs as the smaller covariance recipe. It fits seven exposures per batch using reciprocal whole-frame mean or median temporal standard deviations as weights for first-degree `numpy.polyfit`. The archived lead is the mean and median output blocks in `BIAS_DC_mad3med.ipynb`, code cell 3 using zero-based indices. The retained FITS had October 28, 2024 modification dates. The original covariance files had October 24, 2024 modification dates. The full replay from the retained FITS matched every original digest.

Slurm job `3346340` rebuilt the first batch and independently compared the two files byte for byte with `cmp`. Job array `3346341` rebuilt and matched the other 60 files by SHA-256. The initial scan found 54 covariance paths with backing blobs staged in the source Git index, outside the reachable commit history. The recovery evidence above comes from the FITS replay.

Slurm job `3346380` repeated the rebuild and hash check before removing the 62 original paths. It verified that those paths were absent and that the 217 FITS pairs, notebook source, and installed recipe remained available. The removed files occupied 33,286,028,288 allocated bytes. The removal kept the source Git index and history intact.

Use the same Python environment, thread limits, and root variables as for the 128 × 128 recipe. To verify the fits without publishing files, replace `--output` with `--verify-only` and give a scratch directory. Allow space for two 536,871,040-byte staged files at a time.

```sh
python3 scripts/recover_global_covariance.py \
	--bias-dc "$RTN_PHOEBE_ROOT/c4/BIAS_DC" \
	--manifest docs/phoebe-global-covariance-reconstruction.sha256 \
	--output "$RTN_COVARIANCE_ROOT"
```

## Recompute the full-frame SciPy covariance arrays

The [full-frame curve-fit manifest](phoebe-full-curve-covariance-reconstruction.sha256) lists `cov_b000.npy` through `cov_b030.npy` in each of `fits_curvefit_sigma_true` and `fits_with_curvefit`. Each file is 536,871,040 bytes. The 62 files total 33,286,004,480 logical bytes.

The [full-frame curve-fit script](../scripts/recover_full_curve_covariance.py) uses the same 217 FITS pairs, ordered in batches of seven. Both recipes fit each pixel with SciPy `curve_fit` and `absolute_sigma=True`. The files store C-contiguous, little-endian `float64` values.

| Family | Input `sigma` | NumPy shape |
| --- | --- | --- |
| `fits_curvefit_sigma_true` | Divide temporal standard deviation by `sqrt(10)` after replacing zeros with the batch mean of the nonzero values. | `(16777216, 2, 2)` |
| `fits_with_curvefit` | Add `1e-6` to the temporal standard deviation and divide by `sqrt(10)`. | `(2, 2, 16777216)`, a direct reshape of the per-pixel matrices |

The current sigma recipe comes from `BIAS_DC_mad3med-sigma_false.ipynb`, code cell 2 using zero-based indices. The legacy `fits_with_curvefit` files have November 4 and 5, 2024 modification dates. The nearest surviving notebook lead is `BIAS_DC_mad3med.ipynb`, code cell 2. Replaying the legacy `1e-6` adjustment matched the recorded arrays from the retained October 28 FITS inputs.

Slurm jobs `3346354`, `3346355`, and `3346381` matched all 31 sigma-true files. Jobs `3346377` and `3346378` matched all 31 legacy files. The standalone script rebuilt `cov_b030.npy` for the sigma-true family and `cov_b000.npy` for the legacy family in scratch. `cmp` verified both against the original files.

Slurm job `3346444` rehashed the 62 originals and all 434 retained source FITS files before removing the arrays. It verified that the 62 paths were absent and that the input FITS, source notebooks, and recovery package remained available. The removed files occupied 33,286,028,288 allocated bytes.

Use the same Python environment and thread limits as for the 128 × 128 recipe. Set `RTN_CURVE_FAMILY` to the family you want to restore and use the worker count from your compute allocation. The tested runs used eight workers. Use `--batch` to recover one batch at a time. To check hashes without publishing files, replace `--output` with `--verify-only` and give a scratch directory with room for one 536,871,040-byte staged file per running batch.

```sh
: "${RTN_CURVE_FAMILY:?Set to fits_curvefit_sigma_true or fits_with_curvefit}"
python3 scripts/recover_full_curve_covariance.py \
	--bias-dc "$RTN_PHOEBE_ROOT/c4/BIAS_DC" \
	--manifest docs/phoebe-full-curve-covariance-reconstruction.sha256 \
	--family "$RTN_CURVE_FAMILY" \
	--output "$RTN_COVARIANCE_ROOT" \
	--workers 8
```
