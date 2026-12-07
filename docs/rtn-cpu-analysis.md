# CPU analysis on FEL

Run the C4 or C5 notebook from the project directory with NumPy, SciPy, Astropy, Matplotlib, and a Jupyter kernel. `threadpoolctl` lets a one-worker run fit in the notebook process while limiting already loaded native libraries. Without it, the batch fitter also uses a fresh, native-thread-limited process for a one-worker run.

Set `base` to the intended acquisition directories. Each directory provides a separate preprocessing group. Directory discovery uses lexical filename order and selects `*.fits`. Set `FRAME_GROUPS` to lists of ordered file paths when acquisition order differs from lexical order or when the cohort uses `.fit`. Select the dark-frame sequence before running and keep its manifest for comparison. Each group needs at least two frames.

The notebook defaults reproduce the paper-sized source windows. `ROI` gives zero-based `(row start, row stop, column start, column stop)` indices in the original FITS image. The stops are exclusive. The reader translates cropped-image offsets from the FITS header, including the C5 layout with 44 left overscan columns. For stacked C4 exposures, set `GAIN_PLANE` and choose the matching source row interval. For the standard stacked geometry, high gain starts at source row 0 and low gain starts at 4096.

Set `RTN_SEED` to replay the same PCG64 dither for an unchanged pixel grid and ordered manifest. Rows, columns, and frames define the draw order. Block boundaries and fit-worker count leave the draws unchanged. The dither only affects Anderson–Darling screening. The fitter receives the centered, undithered samples.

`MAX_THREADS` defaults to 4. The fitter also checks the scheduler CPU grant and local CPU availability, including Linux affinity and cgroup quotas. Each worker uses one native compute thread. In PBS, pass the local CPU allocation as `PBS_NCPUS` if the site does not export the grant as `NCPUS`. A nodefile may describe MPI slots. Grant variables take precedence over that fallback. Use one node for this run.

## Batch execution

From the project checkout inside a CPU allocation, run the same detection path without the notebook plots. Supply a private output and scratch location. A manifest is a JSON array with one array of paths per acquisition group, in acquisition order. Relative paths in a manifest resolve against its directory.

```sh
export MAX_THREADS=4
export RTN_SEED=341203
python -m rtn c4 --manifest c4-frames.json --scratch "$TMPDIR" --output c4-results.zip
```

The archive contains the AD map, post-clip standard-deviation map, per-pixel fit alternatives with full covariance, global refit history, a fingerprint of the ordered paths, and stage timings. An existing output archive is retained. The final model list includes `failed` if a candidate cannot be fit. Such pixels retain their coordinates and contribute to the failure diagnostics.

The reader stages one compressed spatial row band across one acquisition at a time, keeping native section dtype in its temporary raw file. It converts bounded pixel blocks to float64 and preallocates one final time-contiguous file across all groups. Workers map that file read-only. Plan for `8 × frames × height × width` bytes for the final file plus space for one raw row band. The default opens each frame once for the paper ROI. Broader runs can tune the row band with `--band-rows` and should size scratch and memory in a representative pilot. The command line removes its staged stack after publishing. The notebook keeps it while diagnostic plots need the traces.

## Scientific baseline

Both cameras now use the paper's Eq. (1) with strict per-pixel bounds at the original temporal median plus or minus ten sample standard deviations. This changes historical C4 preprocessing. The saved notebook outputs capture earlier runs. Recompute them for the current method.

The fit keeps the historical edges, weights, starts, bounds, and strict ordered selection by unweighted SSE. C5's existing shift adjustment and 5G parameter/covariance handling remain part of that comparison baseline. The documented 5G covariance and curve concern would require a separate science comparison. A failed optimizer start is recorded, and the remaining starts can still compete. The pipeline does one global covariance review per pass and keeps the original fewer-than-ten stopping rule.

## Verification

Run `python -m unittest discover -s tests -v`. The generated fixtures exercise physical FITS scaling, lossless compressed section offsets, acquisition boundaries, Eq. (1), exact scalar AD parity, strict candidate selection, histogram boundaries, fitted results across worker counts, global downgrade passes, and empirical curve quantiles.

Both notebooks completed every code cell in fresh Jupyter kernels using generated RICE-compressed FITS inputs. Their two-worker initial and final counts matched the headless archives for the same frame groups and seed.

A local comparison extracted the original notebook fit cells and compared their output at every allowed production component cap on 24 generated traces per camera. At 999 C4 frames and 10,000 C5 frames, retained model labels, starting shifts, parameters, covariances, and scores matched exactly under NumPy 1.26.4 and SciPy 1.13.0. The comparison ran 288 versus 120 solver calls for C4 and 720 versus 207 for C5 when evaluating all cap variants. FEL throughput still requires a representative allocation and data sample. [Performance audit](rtn-performance-report.md)
