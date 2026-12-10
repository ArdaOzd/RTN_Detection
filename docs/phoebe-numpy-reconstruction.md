# Phoebe NumPy reconstruction

On 2026-12-10, the Phoebe scan found 23 legacy RTN `.npz` archives and 186 covariance `.npy` files across the two project trees examined. Four RTN archives have retained copies with identical whole-file SHA-256 digests. The [manifest](phoebe-numpy-reconstruction.tsv) gives each recoverable path, its retained source, its size, and the expected digest. The four paths total 5,796,549,724 logical bytes.

## Restore the four archive copies

Phoebe Slurm job `3346293` read both files in each pair through EOF and verified matching size and SHA-256. The retained files are in `c4/RTN/RTN_res/`. The matching copies are in `c4/RTN/gmm3_1_sph/` and `c4/RTN/gmm3_1_sph_big/`. The restore script copies the retained bytes and checks the manifest before publishing a new file. It also checks the digest of any existing output.

Slurm job `3346299` restored all four files to isolated scratch and independently matched their SHA-256 digests to the originals. Running the script again verified all four existing outputs. The extra and retained files each had distinct inodes, and each extra file had one hard link.

Run the [restore script](../scripts/restore_phoebe_numpy.py) with Python 3.11 or later from the RTN checkout. Set `RTN_PHOEBE_ROOT` to the parent of `c4` on Phoebe and `RTN_RESTORE_ROOT` to the destination parent. Use the same root for both variables to restore the original paths, or use a scratch destination to test the restore.

```sh
: "${RTN_PHOEBE_ROOT:?Set to the parent of c4 on Phoebe}"
: "${RTN_RESTORE_ROOT:?Set to the destination parent}"
python3 scripts/restore_phoebe_numpy.py \
  --source-root "$RTN_PHOEBE_ROOT" \
  --output-root "$RTN_RESTORE_ROOT"
```
