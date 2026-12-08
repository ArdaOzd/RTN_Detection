# RTN project memory

## Repository map

- RTN detects and characterizes random telegraph noise in sCMOS sensors. The [C4 analysis notebook](C4_RTN_analysis.ipynb) and [C5 analysis notebook](C5_RTN_analysis.ipynb) contain historical results. Supply the intended acquisition directories or an ordered manifest to rerun them. Both support original and registered crop geometry. [Notebook setup](docs/metacentrum/README.md#before-running-rtn)
- The [CPU analysis guide](docs/rtn-cpu-analysis.md) describes the shared notebook and headless the working-data host path. Set the intended acquisition group order explicitly for reproducibility.
- The [paper](papers/2505.24540.pdf) and [index of its 17 references](<paper references/README.md>) describe the original research. The [repository graph](graphify-out/graph.html) maps relationships in the November 24, 2026 snapshot.
- The [quadrant crop script](scripts/crop_first_quadrant.py) prepares camera manifests and processes and verifies images. The [PBS wrapper](scripts/crop_first_quadrant.pbs) runs one batch per job or subjob and checks FITS checksums. The [layout audit](scripts/verify_crop_layout.py) verifies the directory and companion-file mapping. Use `--phase full --publish-list` to publish the processed image list after a successful audit. A full layout audit expects readable source and output roots from the prepared manifest.

## Hosts and schedulers

RTN host observations as of 2026-12-05. Check live resources and limits before sizing a job or transfer.

| System | Access and role | Scheduler and storage |
| --- | --- | --- |
| Original-data cluster | `ssh <original-cluster-alias>` uses `<original-cluster-account>@<original-cluster-login>` and landed on `<original-cluster-host>`. Home of the original C4 and C5 acquisitions. | Slurm for compute. Use `sinfo`, `sbatch`, `squeue`, and `sacct`. Run large scans on a compute node. Camera directories are on BeeGFS. [the original-data cluster inventory](docs/phoebe-camera-inventory.md) |
| Working-data host | `ssh <working-host-alias>` from the Mac uses the working-data host VPN and connects as `<working-host-account>` to `<working-hostname>`. Home of the working first-quadrant dataset. | OpenPBS 23.06.06 on a single login and execution node. AMD Ryzen 7 9700X with 8 cores and 16 threads, about 60.4 GiB RAM visible to Linux, and one NVIDIA GeForce RTX 4090. `/mnt/data` is Btrfs on `<configured-storage-export>`, about 15 TiB total. |
| MetaCentrum (national grid) | MetaCentrum has its own accounts and frontends. The FZU frontend is `metafzu.metacentrum.cz`, with home storage on `/storage/praha1`. The 2026-12-05 documentation check left account login and job submission unverified. | OpenPBS on the grid, with frontend-specific homes under `/storage`. Check the account, frontend, volumes, and queues before use. The local guide includes an offline copy of the official documentation. [MetaCentrum guide](docs/metacentrum/README.md) · [Access and storage](docs/metacentrum/access-and-storage.md) |

Angle-bracketed values are placeholders. Resolve the host and account in-process from the configured SSH aliases. Use the checkout and mounted filesystems on the selected host to locate the data and archive roots. Report presence, accessibility, or manifest verification status.

The original-data cluster's `cpu` partition listed 17 nodes with 128 configured Slurm CPUs and about 503 GiB configured RAM per node, including `n4`, which ran the crop audit. Its `gpu` partition listed two other nodes with eight A100 GPUs each. These are Slurm inventory observations from `sinfo` and `scontrol`. Access depends on the account and partition. [the original-data cluster hardware](https://hpc.ceico.cz/systems/phoebe/infrastructure/) · [CEICO Slurm guide](https://hpc.ceico.cz/compute/)

On the working-data host, use `/opt/pbs/bin` for `qsub`, `qstat`, `qdel`, and `pbsnodes`, or add it to the shell's `PATH`. Reuse the portable command syntax in the PBS guide and resolve resources and scratch paths on the working-data host itself. `/opt/pbs/bin/qstat -Qf cpuq workq` and `/opt/pbs/bin/pbsnodes -a` show the live setup. On MetaCentrum, omit `-q` for ordinary jobs to use the grid's routing queue. [PBS job guide](docs/metacentrum/jobs.md)

On the working-data host, submit CPU-only work with `qsub -q cpuq`. Use `workq` for GPU requests. The live checks showed a limit of 14 CPUs and 48 hours in `cpuq` and eight CPUs, one GPU, and four hours in `workq`. Both queues reported a `64gb` memory limit and defaults of one CPU, `1gb` of memory, and one hour. The default queue was `workq`, which also requested one GPU by default. During the migration, a second `cpuq` job for `<working-host-account>` waited on the per-user running-job limit while a `workq` job could run concurrently.

## Camera data

The original directories remain in the original-data cluster's BeeGFS home. First-quadrant crops live on the working-data host as of 2026-12-05.

| Camera | the original-data cluster original root | the working-data host crop root, relative to `<working-data-root>` | FITS count | Original bytes | Crop bytes |
| --- | --- | --- | ---: | ---: | ---: |
| C4 | `<original-cluster-data-root>` | `c4_img_1q/` | 206,059 | 3,235,830,577,920 | 804,221,697,600 |
| C5 | `<working-host-data-root>` | `c5_img_1q/` | 13,858 | 839,183,492,160 | 210,200,486,400 |
| Total | | | 219,917 | 4,075,014,070,080 | 1,014,422,184,000 |

- The crop takes the first quadrant in FITS pixel coordinates after accounting for overscan. For dual-gain C4, it takes each plane's first quadrant and stacks the cropped planes in high-then-low order. The image HDU and lossless `RICE_1` compression are preserved where present. Crop provenance is in the FITS header, including `QUADRANT`, `ORIGNAX1`, `ORIGNAX2`, and source pixel bounds. [Crop implementation](scripts/crop_first_quadrant.py) · [Raw FITS formats](docs/phoebe-camera-inventory.md#image-formats-and-dimensions)
- The source inventory found 120 C4 `.fit` frames, zero sidecar files, and four empty C5 `.ipynb_checkpoints` directories. All four appear in the crop tree with the `_1q` suffix. [Source inventory](docs/phoebe-camera-inventory.md#files-and-directories)
- The Mac relayed the Phoebe-to-FEL transfer over the working-data host VPN without staging FITS files. Before removing the original-data cluster crop copy on 2026-12-05, independent source and destination inventories matched every relative file path, file length, and SHA-256. The inventories matched 4,261 C4 and 17 C5 directories, including the camera roots. The verification receipt records comparison SHA-256 `21d8bf86e1ce51eb3ecaccf04f58665e2bf008d515e8b8d3eba2ed1ce5089510` for the matched content and layout.
- `<source-preservation-archive>` contains 219,917 sorted FITS paths relative to that the working-data host root. The same list is the sole remaining entry in the original-data cluster's `<working-host-retained-archive-root>`. Both copies matched SHA-256 `ab6cdfc47998f03fee6409a630cd0d4d28c1ae0ae3b9379f54bb972be4ffe2eb` on 2026-12-05.
- 2026-12-08, the working-data host image inventory. `<local-verification-inventory>` lists exposure settings, sensor-temperature provenance, and direct FITS file counts for each image folder. A full header scan and independent folder readback covered 219,917 FITS files in 4,247 folders. All images record exposure. `CCDTEMP` gives measured detector temperatures for 120 external C4 files. A C5 folder label supplies a nominal temperature for 102 files. The working-data host archive contains only FITS files and the path manifest.

## Project decisions and preferences

- 2026-12-05, RTN project. The user wants this document to stay current throughout the project and capture what future agents need to know about progress, decisions, and preferences. [Maintenance instructions](AGENTS.md)
- 2026-12-05, RTN project. The user requires agents to never print or display sensitive data or save it to project memory or any other agent memory. [Sensitive-data instructions](AGENTS.md#sensitive-data)
- 2026-12-08. Read project memory in-process and report only the non-sensitive facts needed for the task. The [project memory check](scripts/check_project_memory.py) reports line numbers and finding types, including for the staged memory. [Repository instructions](AGENTS.md#sensitive-data)
- 2026-12-05, C4/C5 quadrant delivery. Keep the complete first-quadrant dataset, including coadds and `.fit` frames. Preserve filenames and extensions, mirror directories with the `_1q` suffix, and carry over companion files and hidden or empty directories. List crop FITS paths relative to the output root. [Layout audit](scripts/verify_crop_layout.py)
- 2026-12-05, Phoebe-to-FEL migration. The working-data host became the working crop location. The scope of this move included removing the original-data cluster crop copy after the full cross-host verification recorded in [Camera data](#camera-data).

- 2026-12-05: The [CPU performance audit](docs/rtn-performance-report.md) reviews the C4 and C5 notebooks at `b06d87ea38aa` against the RTN paper. It records the clean-kernel C4 refit blocker, synthetic serial timings, and the scientific equivalence checks needed before testing FITS reads, fit reuse, or bounded parallelism on the working-data host. The working-data host speedup remains unmeasured.

- 2026-12-07, CPU analysis. Both notebooks now use the paper's per-pixel sample SD in Eq. (1), including C4. Bounded FITS sections feed a PCG64 dithered AD screen and cached Gaussian solves. The fit budget defaults to four CPUs including the parallel coordinator. The headless run supports bounded row bands for wide windows and writes numeric archives. Generated-input checks covered FITS sections, batched AD, fitting parity, and fresh notebook and headless execution. Local retained-mode timings and their scope are recorded in the [performance report](docs/rtn-performance-report.md#integrated-retained-mode-timing). [CPU analysis guide](docs/rtn-cpu-analysis.md#verification)

- 2026-12-08, four-CPU FEL benchmark. The initial benchmark and the repeat each ran C4 followed by C5 from `b03859f` on the same 1,000 real first-quadrant FITS frames per camera and each camera's 256 × 256 paper ROI. Both jobs used four logical CPUs across two physical cores and three fit workers. C4 initially took 88.03 s and peaked at 767.0 MiB of process-tree PSS. C5 took 145.30 s and peaked at 772.1 MiB. The repeat measured 705.2 MiB mean PSS for C4 and 715.8 MiB for C5, with peaks of 766.1 MiB and 772.2 MiB. C4 and C5 averaged 66.2% and 67.9% of the four-CPU grant, respectively. Both repeated archives passed readback and matched the initial manifests, AD and RMS maps, fit records, and refit records. The [FEL benchmark](docs/rtn-fel-cpu-benchmark.md) links to the PSS samples and describes the time-weighted calculation.
