# Phoebe camera image inventory

The December 4, 2026 inventory found **219,917 FITS files totaling 4,075,014,070,080 bytes** under `$RTN_SOURCE_PARENT` on Phoebe. The count includes the `.fit` files in C4's external observations and the coadded images in both trees.

`$RTN_SOURCE_PARENT` denotes the parent of the inventory folders on the source host. `$RTN_RETAINED_ARCHIVE_ROOT` denotes the directory holding the retained archive on the working-data host. Resolve these locations using the configured hosts and storage in [project memory](../MEMORY.md) before running the inventory commands.

## Files and directories

The table gives logical file sizes. Directory counts include the input root. File depth counts the file name as one level, so a file immediately below the root has depth 1.

| Input root | Regular files | Bytes | Directories | File depth and count |
| --- | ---: | ---: | ---: | --- |
| `$RTN_SOURCE_PARENT/img` | 206,059 | 3,235,830,577,920 | 4,261 | 2: 2, 3: 4,133, 4: 201,864, 6: 60 |
| `$RTN_SOURCE_PARENT/img_c5` | 13,858 | 839,183,492,160 | 17 | 1: 2, 2: 10,723, 3: 3,133 |

Both trees are ordinary directories on the same BeeGFS mount. The recursive walk found zero symlinks, zero inventory errors, and no other file extensions.

On December 4, 2026 at 10:46 UTC, Slurm job `3340397` matched all 219,917 live FITS paths to the active crop manifests, with zero missing paths or duplicates. It found no non-image files, including `.head` sidecars, and no special filesystem entries. Every C4 directory contains a FITS file among its descendants.

C5 has four empty directories that the image manifests do not cover. They are `.ipynb_checkpoints`, `dark_0.1/.ipynb_checkpoints`, `dark_1/.ipynb_checkpoints`, and `dark_temp_-10_1/.ipynb_checkpoints`. These directories are the only hidden entries in either tree.

| Tree and extension | Files | Bytes | Min bytes | Median bytes | Max bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| C4 `.fits` | 205,939 | 3,231,802,955,520 | 1,365,120 | 12,168,000 | 272,638,080 |
| C4 `.fit` | 120 | 4,027,622,400 | 33,563,520 | 33,563,520 | 33,563,520 |
| C5 `.fits` | 13,858 | 839,183,492,160 | 60,321,600 | 60,336,000 | 816,485,760 |

### C4 layout

C4 has 19 dated directories from `2024_03_23` through `2024_06_02` and an `external` directory. A typical acquisition places a coadd beside a timestamp directory containing individual frames.

```text
img/
  2024_05_24/
    lohi_test/
      20240524_150837.fits
      20240524_150837/
        20240524_150838.614557.fits
  external/
    C4-test-data/
      LQ-Hya/
        z20240117000152.fit
```

The 120 external frames comprise 20 LQ Hya observations, 40 flat frames, and 60 dark frames. The darks have 10 exposures at each of 1, 4, and 5 seconds for each of the 12-bit high-gain and 16-bit low-gain modes. The flat folders contain 20 frames per mode. The flat files record `IMAGETYP=target`.

### C5 layout

| C5 group | FITS files |
| --- | ---: |
| Top-level coadds `20241223_034059.fits` and `20241223_211535.fits` | 2 |
| `20241223_034059/` | 10,000 |
| `20241223_211535/` | 721 |
| `dark_0.1/` | 332 |
| `dark_1/` | 1,146 |
| `dark_10/` | 162 |
| `dark_5/` | 1,393 |
| `dark_temp_-10_1/` | 102 |

A sequence can sit directly below the root, as in `20241223_034059/20241223_115640.008189.fits`, or below an exposure group, as in `dark_10/20241220_172256/20241220_173007.660591.fits`.

## Image formats and dimensions

Dimensions are listed in FITS order, width × height. In a NumPy array the height comes first. HDU indices start at zero. The 16-bit samples have `BSCALE=1` and `BZERO=32768`, giving unsigned 16-bit pixel values after FITS scaling. Compressed frames use `RICE_1` with tiles one row high and the full image width.

| Acquisition | FITS dimensions | Individual frames | Coadds |
| --- | --- | --- | --- |
| C4-16000EC standard | 4160 × 4096 | Compressed image at HDU 1 after an empty primary | Uncompressed float64 image at HDU 0 |
| C4 without overscan | 4096 × 4096 | Compressed image at HDU 1 | Uncompressed float64 image at HDU 0 |
| C4 `lohi_test` and `lohi_dark_0.1` | 4160 × 8192 | 1,028 compressed images at HDU 1 | Three uncompressed float64 images at HDU 0 |
| C4 external `.fit` | 4096 × 4096 | 120 uncompressed unsigned 16-bit images at HDU 0 | None observed |
| C5A-100M | 11664 × 8750 | Compressed image at HDU 1 after an empty primary | Uncompressed float64 image at HDU 0 |

The [C4 analysis notebook](../notebooks/C4_RTN_analysis.ipynb) removes the rightmost 64 columns as overscan on 4160-wide standard frames. Sampled standard frames record either 16-bit HDR or 16-bit low-gain readout. The dual-gain images record `READMODE=0 / 12-bit hi+lo` and contain two 4096-row planes of the same detector, high gain followed by low gain from the FITS origin. The `lohi_test` folder contains 28 files. The `lohi_dark_0.1` folder contains 1,003. [Moravian C4 camera manual, p. 19](https://www.gxccd.com/download/C4%20Manual.pdf#page=19)

The 206 sampled headers had no WCS, detector-section, acquisition ROI, or Bayer keywords. Camera headers can supply coarse `RA` and `DEC` and, on the external files, `CCDXSIZE` and `CCDYSIZE`. The external files use `EXPTIME` where the other camera files use `EXPOSURE`. All 120 external files have `CHECKSUM` and `DATASUM`. These cards also appear in both physical HDUs of 44 sampled C4 compressed files. The sampled C5 files had neither card.

## Destination storage

`$RTN_RETAINED_ARCHIVE_ROOT` did not exist at the inventory snapshot. Its parent is on BeeGFS and had 40,907,658,231,808 bytes available, about 37.2 TiB. BeeGFS reported unlimited hard byte and chunk-file quotas for the account and for the `<working-host-account>` and `c4` groups. `df -i` did not report aggregate inode capacity for the mount. The capacity is shared. [CEICO storage documentation](https://hpc.ceico.cz/systems/storage/#home-directories)

Keeping a quarter of each active image, including a quarter of each plane in the dual-gain inputs, would require roughly 2.55 TB before FITS headers if written uncompressed at the sampled native data types. The estimate uses the observed coadd sizes and compressed frame profiles. Actual storage use depends on output encoding and the number of float64 coadds.

## Measurement scope

Phoebe Slurm job `3340356` measured C4 path metadata and file lengths. Job `3340357` independently counted directory entries and sampled acquisition headers on the compute node. Job `3340358` measured every C5 file length and identified examples of the C4 data variants. Job `3340359` checked the headers of all 1,031 files in the two known dual-gain groups and all 120 external C4 files.

Job `3340360` opened a representative sample of 196 C4 and 10 C5 files with Astropy 7.1.1 on Python 3.12.14. It read all HDU headers and checked their padded lengths against the actual file lengths. The sample produced zero header warnings or file-length mismatches. FITS payload and checksum integrity for the full input set remain unverified.

The GNU `find` command below reproduces the type, depth, and logical size observations. Run the scans inside a Phoebe compute allocation. [CEICO Slurm documentation](https://hpc.ceico.cz/compute/)

```sh
: "${RTN_SOURCE_PARENT:?Set RTN_SOURCE_PARENT to the parent of the inventory folders}"
for root in "$RTN_SOURCE_PARENT/img" "$RTN_SOURCE_PARENT/img_c5"; do
  find "$root" -printf '%y\t%d\t%s\t%f\n' |
    awk -F '\t' '
      $1 == "f" { count[$2]++; files++; bytes += $3 }
      $1 == "d" { dirs++ }
      $1 == "l" { links++ }
      END {
        printf "files=%d bytes=%.0f dirs=%d links=%d\n", files, bytes, dirs, links
        for (depth in count) print depth, count[depth]
      }'
done
```
