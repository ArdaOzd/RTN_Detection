# Paper tile replay

The Phoebe workspace is `CODES/NEW_CODES/paper-block-20261211` relative to the cluster home directory. Each camera's original tile has a lossless NumPy gzip archive in `inputs/c4/` or `inputs/c5/`. The matching `tile.json`, `frames.jsonl`, and `raw-archive.json` are in the same directory. The fitted and prepared results use the native FITS directory order recorded in the frame manifest. The separate `chronology.json` records normalized exposure timestamps without changing that order.

| Camera | Acquisition | Frames | Zero-based row and column range | Gzip bytes | Decoded NumPy bytes |
| --- | --- | ---: | --- | ---: | ---: |
| C4 | `20240328_152543` | 999 | `[0, 256)` | 50,225,777 | 130,941,056 |
| C5 | `20241223_034059` | 10,000 | `[256, 512)` | 441,783,061 | 1,310,720,128 |

Both archives store the original HDU 1 physical values in frame–row–column order as little-endian `uint16`. C4's right-edge overscan is outside its tile. The archive job decoded each complete gzip stream and matched the original NumPy SHA-256. `raw-archive.json` records SHA-256 for both the gzip and decoded NumPy files.

Run the following from the Phoebe replay workspace on a CPU compute node with the study's Python 3.11 environment active. Use `c5` for the other camera. The command verifies the compressed bytes and the complete restored NumPy file before publishing the output.

```bash
python -m NEW_CODES.archive_paper_tile restore \
  --input inputs/c4 --output inputs/c4/raw.npy
```

## Replay the local report

Open `NEW_CODES/results/report.html` or rebuild it from the frozen report configuration. The workspace holds both cameras' full histogram archives, fit and trial arrays, covariance matrices, and verification records under `NEW_CODES/results/`. The [artifact manifest](results/result-manifest.json) records exact sizes and SHA-256 digests.

```bash
python -m NEW_CODES.render_report \
  --config NEW_CODES/results/report-config.json \
  --output NEW_CODES/results/report.html
python -m NEW_CODES.verify_results --report NEW_CODES/results/report.html
```

The fit coordinates use zero-based row and column order. The report's block coordinates start at `(0, 0)`. Sensor coordinates add the camera's tile origin. Each fit archive maps its rows back to the shared histograms through `candidate_index`. The compressed raw tiles reside on Phoebe for checks that require frame-level pixel values.
