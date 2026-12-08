# CPU analysis on FEL

Run the C4 or C5 notebook from the project checkout. Install the CPU and plotting dependencies into its Python environment with `python -m pip install -r requirements.txt`. Use the same environment for the headless command and the Jupyter kernel.

## Acquire and configure

Set `base` in the input settings cell to the intended acquisition directories. Each directory provides a separate preprocessing group. Directory discovery follows the original nonrecursive `*.fits` glob order. To freeze the contributing paths and acquisition order, supply `RTN_MANIFEST`, or set `FRAME_GROUPS` directly. A manifest is a JSON array with one array of paths per acquisition, in order. Relative paths resolve against the manifest directory. A manifest can include `.fit` frames. Each group needs at least two frames.

To rerun an earlier acquisition, copy the directories from your earlier notebook's `base` setting or build an ordered manifest from those directories. The project still has the original notebook source at `e1d6679`. Outputs saved in the notebook record earlier runs. Run all cells for a consistent result with this implementation.

The defaults select the paper-sized windows. `ROI` gives zero-based `(row start, row stop, column start, column stop)` indices with exclusive stops. C4 uses active detector coordinates within the selected gain plane, after overscan removal. Stacked C4 frames default to high gain. Set `GAIN_PLANE='low'` to use the other plane with the same plane-relative coordinates. C5 uses archived source HDU 1 coordinates. The reader translates cropped-image offsets from the FITS header, including the C5 layout with 44 left overscan columns.

## Resource and seed controls

`MAX_THREADS` defaults to 4 for the entire fit run. Serial fitting uses one CPU. Parallel fitting reserves a CPU for the coordinator and assigns one native thread to each process. A four-CPU budget normally permits up to three fit workers. Actual limits account for scheduler grants, process affinity, cgroup quotas, the host, and the number of pixel batches. Use one node per job. If the PBS site does not export the local grant as `NCPUS` or `PBS_NCPUS`, check the effective fit count reported by the run, especially if the PBS nodefile describes MPI slots.

Set `RTN_SEED` to replay the same PCG64 dither for an unchanged pixel grid and ordered manifest. Keep the same library versions when comparing fitted outputs across runs. Rows, columns, and frames define the draw order. Block boundaries and fit-worker count leave the draws unchanged. Dither applies only to Anderson–Darling screening. The histogram fitter receives the centered, undithered samples.

## Batch execution

From the project checkout inside a CPU allocation, run detection without diagnostic plots. Point scratch at the approved job storage and choose a new private archive path. The default storage mode chooses between a retained scratch stack and row-band processing. An explicit mode lets you compare the same workload or impose a scratch budget.

Retain the centered stack for a paper-sized ROI.

```sh
export MAX_THREADS=4
export RTN_SEED=341203
python -m rtn c4 --manifest c4-frames.json --scratch "$TMPDIR" \
  --storage retained --output c4-results.zip
```

Stream a wider C5 window through a bounded row band.

```sh
python -m rtn c5 --manifest c5-frames.json --scratch "$TMPDIR" \
  --roi 256 512 256 4864 --storage banded --scratch-mib 8192 \
  --output c5-wide-results.zip
```

The default `--storage auto` uses up to 16 GiB of available scratch before choosing the banded path. Override that ceiling with `--scratch-mib`. The `--band-mib` setting controls the preprocessing and screening buffer sizes. Pass `--candidate-limit 0` to fit every eligible pixel. The default global cap is one million. The preflight reports the resolved storage path and the expected first-pass FITS opens per frame.

Retained mode decodes each frame's selected section once, uses bounded preprocessing buffers, and writes time-contiguous float64 traces to shared scratch. On Astropy 6, the RICE reader accesses only the custom crop cards from the compressed binary-table header. Section decoding uses the standard Astropy API on every release, and other metadata layouts use the public image header. A retained 256 × 256 C5 stack with 10,000 frames occupies about 4.88 GiB. Banded mode stages a common window across the selected frames, then reuses that scratch for the next band. The global candidate cap and covariance review apply to the whole ROI even in banded mode. When the cap is smaller than the ROI, banded mode screens the full ROI first. It then fits globally selected coordinates in their deterministic order and rereads only earlier bands that contain selected pixels. Disabling the cap allows screening and fitting in the same pass. Notebook diagnostics retain the centered stack while plots need it.

Where scratch supports allocation reservation, both paths reserve the trace file before reading frames and fail early on insufficient space or quota. Filesystems without reservation support rely on the free-space check. Keep additional headroom for the result archive and concurrent scratch use.

The archive contains the AD map, post-clip standard-deviation map, per-pixel fit alternatives with full covariance, global refit history, a fingerprint of the ordered paths, and stage timings. Existing output archives are retained. The final model list includes `failed` when the mandatory one-Gaussian reference fails or the candidate trace cannot be fit. These records retain their coordinates and failure reasons.

## Scientific baseline

Both cameras use the paper's Eq. (1) with strict per-pixel bounds at the original temporal median plus or minus ten sample standard deviations. This changes historical C4 preprocessing. Each acquisition group is clipped and centered separately before fitting or screening its combined trace.

The fit keeps the historical edges, weights, starts, bounds, and strict ordered selection by unweighted SSE. C5's existing shift adjustment and 5G parameter/covariance handling remain part of the baseline. The documented 5G covariance and curve concern would require a separate science comparison. Optional optimizer failures are recorded and the remaining starts can still compete after a successful 1G reference. The pipeline does one global covariance review per pass and keeps the original fewer-than-ten completed-refits stopping rule.

## Verification

Run `python -m unittest discover -s tests -v`. The generated fixtures exercise physical FITS scaling, lossless compressed section offsets, acquisition boundaries, Eq. (1), exact scalar AD parity, strict candidate selection, histogram boundaries, fitted results across worker counts, global downgrade passes, and empirical curve quantiles.

Run `python scripts/verify_rtn_integration.py` for retained, banded, and serial/parallel archive comparisons. Install `nbclient`, `nbformat`, and `ipykernel` in the same environment to exercise every notebook code cell in a fresh Jupyter kernel. The checker uses generated RICE-compressed FITS data and reads the archives back to compare AD maps, RMS maps, fit records, and refit histories.

A local comparison extracted the original notebook fit cells and compared their output at every allowed production component cap on 24 generated traces per camera. At 999 C4 frames and 10,000 C5 frames, retained model labels, starting shifts, parameters, covariances, and scores matched exactly under NumPy 1.26.4 and SciPy 1.13.0. The comparison ran 288 versus 120 solver calls for C4 and 720 versus 207 for C5 when evaluating all cap variants. The December 8 FEL benchmark measured the current headless modes on 1,000 real frames per camera with a four-CPU grant. [FEL benchmark](rtn-fel-cpu-benchmark.md) · [Local performance audit](rtn-performance-report.md)
