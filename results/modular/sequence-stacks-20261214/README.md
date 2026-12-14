# First-block arrays on FEL

14 December 2026 · [Read a stack](../../../docs/sequence-stacks.md) · [Exporter](../../../scripts/sequence_stacks.py) · [Verifier](../../../scripts/verify_sequence_stacks.py) · [Processing ledger](../../processing.jsonl)

**FEL has one memory-mappable array for each of the 3,249 multi-frame sequences.** For a folder `example_1q/`, use the sibling `example_1q1b.npy`. Each sequence has a distinct name even when many share the same parent. The average FITS files and original frames remain in place.

| Camera | Stacks | Individual frames | NPY bytes including headers |
| --- | ---: | ---: | ---: |
| C4 | 3,242 | 201,023 | 26,348,901,632 |
| C5 | 7 | 13,854 | 1,815,872,384 |
| **Total** | **3,249** | **214,877** | **28,164,774,016 (26.23 GiB)** |

## Interpretation

- Both cameras use rows and columns 0–255 in the stored quadrant, in the original array orientation. The first 256 rows of a stacked dual-gain C4 crop belong to the high-gain plane.
- Each C-order array holds unsigned 16-bit physical pixel values in `(256, 256, N)` order. The last axis follows case-sensitive filename order within the sequence. No temporal centering, statistical screening, histogramming or fitting was applied during conversion.
- The [modular reader](../../../codes/modular/images.py) maps the file read-only and exposes a frame-first view. A pixel trace occupies consecutive samples. The original source file is hashed during analyzer preparation. Renamed files can specify `--npy-layout frames-last`.
- C5's paper region is offset by 256 pixels along both axes. Both paper acquisitions also have their own recorded frame order. These arrays support new top-left analyses. The [original paper inputs](../../paper_tile_replay.md) remain necessary for the matched performance study.

## Checks and recovery

The FEL inventory listed 219,917 FITS files. The conversion excluded 4,139 averages and 901 individual frames in singleton folders. An independent comparison of the inventory with the run manifest found **zero missing folders, extra folders, duplicate outputs or frame-count differences**.

The writer checked every array's dimensions, dtype, length and frame-ordered pixel digest against the decoded FITS sections before publication. Atomic, no-replace publication preserved existing files. The final pass wrote 3,236 arrays and checked the 12 pilot outputs plus one completed C5 array from the interrupted attempt. All 13 matched their earlier file digests.

The first full attempt wrote small frame batches into a time-contiguous mapped file. On the largest sequences, scattered writes repeatedly dirtied pages. The conversion was stopped to limit shared filesystem traffic. Only four unfinished scratch files with matching process, file and inode records were removed. The corrected writer stages one array per worker in RAM and saves it sequentially. The ledger retains the stopped attempt's nonzero exit (271), so the experiment status reflects that failure even though the replacement conversion succeeded.

The private `stacks.jsonl` holds the frame order and both SHA-256 digests per sequence. Locate it with the conversion run UUID in the execution checkout's [private processing index](../../../docs/processing.md#find-logs-and-results). The combined manifest fingerprint is `ff0e041e4973a8c5ebe2a787de2867645fc650dc8959c69c1b564d9e1aa783d5`. To reproduce it, sort the records by directory relative to the parent of the camera roots. For each, serialize the list of relative directory, NPY digest, ordered pixel digest and ordered filenames using Python JSON with default ASCII escaping and separators `(',', ':')`. Hash the concatenated UTF-8 lines with a newline after every record.

A separate CPU job reopened **all 3,249 published arrays** with `ImageReader.read_npy`. The file lengths and SHA-256 digests matched, and hashing the frame-first views recovered the original ordered pixel digest of every sequence. This pass verified 214,877 frames and decoded zero FITS files. It checked the saved pixel stream against the writer's digests. The local end-to-end test separately compared the analyzer's FITS and mapped NPY paths on a synthetic C5 sequence and reproduced the screening, histogram and fit archives byte for byte.

## Compute and timing

All five OpenPBS jobs ran sequentially in the FEL CPU queue on a Ryzen 7 9700X. No GPUs were requested or used (0 GPU-hours, GPU utilization and VRAM inapplicable). No solver ran during conversion or readback. The conversion jobs used four worker processes with one native numerical thread each, a coordinator and a process-management helper. Verification used one serial process with a single native numerical thread. The process counts and thread peaks below include monitoring and runtime helpers.

| Stage | Wall limit | PBS elapsed | CPU seconds | Avg CPUs / grant | Utilization | RAM grant | PBS memory | Peak tree RSS | Processes / threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversion pilot, 12 sequences | 5m | 21s | 15 | 0.71 / 5 | 14.3% | 4 GiB | 2,423 MiB | 348 MiB | 6 / 9 |
| Stopped conversion, 1 sequence published | 2h 30m | 5m 38s | 76 | 0.22 / 5 | 4.5% | 10 GiB | 10,240 MiB | Unavailable | 6 / 9 observed |
| Complete conversion, 3,249 sequences | 3h | 1h 09m 36s | 2,783 | 0.67 / 5 | 13.3% | 12 GiB | 12,288 MiB | 2,018 MiB | 6 / 9 |
| Reader pilot, 12 sequences | 3m | 0s recorded | 0 recorded | 1.00 / 1¹ | 99.8%¹ | 2 GiB | 56 MiB | 82 MiB | 1 / 2 |
| Full reader check, 3,249 sequences | 20m | 1m 22s | 39 | 0.48 / 1 | 47.6% | 4 GiB | 4,096 MiB | 1,321 MiB | 1 / 2 |

¹ The reader pilot was shorter than the scheduler's one-second resolution. Its own timer measured 0.161 s elapsed and 0.161 CPU-seconds. Other job utilization values use PBS CPU time divided by walltime and reserved logical CPUs. PBS reports job memory using `resources_used.mem`, with no sampling interval supplied. The separate Linux process-tree RSS sums resident memory every second and at process boundaries. Shared pages may be counted multiple times. The stopped attempt only has a live process snapshot, so its process and thread counts are lower bounds.

- The successful conversion and full readback together took **1h 10m 58s** against 3h 20m requested. The conversion process measured 4,175.73 s and the verifier 81.59 s. Conversion includes directory discovery, FITS reads, assembly, writes and pre-publication readback. Across overlapping workers, the sequence receipts sum to 13,661.17 worker-seconds for input and writing and 53.80 for checking and publication. These sums cannot be added to walltime. Setup and FITS-only walltime were not isolated.
- Including both pilots and the stopped attempt, the five jobs used **1h 16m 57s** of the 5h 58m requested. PBS charged 2,913 CPU-seconds (0.809 CPU-hours), averaging 0.63 CPUs, or 12.8% of 22,757 granted CPU-slot seconds. The first start to final completion took 1h 22m 23s, including 60 s queued for the complete conversion and gaps between jobs. The jobs did not overlap.

## Reproduction records

Experiment `01a27657-ffde-70a7-a3f2-ac2f62a1b688` used Python 3.11, NumPy 2.2.6 and Astropy 7.1.1. All jobs ran from clean execution checkouts matching their submitted revisions. The [ledger](../../processing.jsonl) gives full Git hashes and accounting. The [guide](../../../docs/sequence-stacks.md) covers replay and verification. There is no random seed in the conversion.

| Stage | Commit | Job UUID | Process UUID |
| --- | --- | --- | --- |
| Conversion pilot | `4ec5068` | `01a27660-b7e1-75d6-8406-f09c045daf4b` | `01a27660-ba7a-7190-9c61-8a0b6b618fc6` |
| Stopped attempt | `4ec5068` | `01a27661-b70a-7ff8-8646-d37cb9ac22ea` | `01a27661-b992-7209-ab1e-1a578965dc37` |
| Complete conversion | `1074046` | `01a27668-1852-71ba-9ad7-41467dc8c83d` | `01a27669-04d6-74ec-82a9-5ca04b9dc69b` |
| Reader pilot | `137e94a` | `01a276a9-d7b3-7522-b83b-8d3b02235ef8` | `01a276a9-da6b-783f-a962-35e12c949f08` |
| Full reader check | `137e94a` | `01a276aa-d97e-705f-aab2-a52a82e42035` | `01a276aa-dc3f-7576-9dad-da30d562c194` |
