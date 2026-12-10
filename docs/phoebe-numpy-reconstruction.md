# Phoebe NumPy reconstruction

On 2026-12-10, the Phoebe scan found 23 legacy RTN `.npz` archives and 186 covariance `.npy` files across the two project trees examined. Four RTN archives have retained copies with identical whole-file SHA-256 digests. The [manifest](phoebe-numpy-reconstruction.tsv) gives each recoverable path, its retained source, its size, and the expected digest. The four paths total 5,796,549,724 logical bytes.

## Run from the Phoebe recovery folder

Phoebe has an owner-private `numpy_recovery_2026-12-10` directory in the account home. Change into the directory for your recipe, then run its command below. The package directories preserve the `docs` and `scripts` layout used in the commands.

| Recipe | Directory inside `numpy_recovery_2026-12-10` |
| --- | --- |
| Restore the four archive copies | `.` |
| Verify the retained covariance FITS | `.` |
| Recompute 128 × 128 covariance arrays | `small-covariance-688b246` |
| Recompute full-frame mean and median covariance arrays | `global-covariance-b7dfaa5` |

## Restore the four archive copies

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
