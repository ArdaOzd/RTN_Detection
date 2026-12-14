# First-block sequence arrays

For an acquisition folder named `example_1q/`, open **`example_1q1b.npy` in its parent**. The suffix means first quadrant (`1q`), first block (`1b`). Each sequence has its own file even when several share a parent. A corresponding average FITS image, where present, stays separate.

| Property | Value |
| --- | --- |
| Stored shape | `(256, 256, N)` in row, column, frame order |
| Region | Rows and columns 0–255 of each stored first quadrant on C4 and C5, with no axis flip |
| Values | Little-endian unsigned 16-bit physical pixel values after FITS scaling |
| Frame order | Case-sensitive filename order within the sequence, including both `.fit` and `.fits` |
| Selection | At least two individual frames in a folder. Frames in other folders belong to separate sequences |
| Processing | No averaging, clipping, centering, statistical screening or fitting |

## Read a sequence

Set `folder` to the sequence directory. The relative example assumes the current directory is its parent.

```python
from pathlib import Path
import numpy as np

folder = Path("example_1q")
path = folder.with_name(folder.name + "1b.npy")
block = np.load(path, mmap_mode="r", allow_pickle=False)
n_frames = block.shape[2]
first_image = block[:, :, 0]
pixel_trace = block[42, 17, :]
```

The last axis puts each pixel's samples together in the new arrays. Read-only mapping lets NumPy access the saved data without reopening FITS files. Keep the sequence and its private ordered manifest together when interpreting the frame index. Filename order need not match the recorded directory order used in the paper.

The [modular analyzer](../codes/modular/analyzer.md#inputs-and-stage-boundaries) accepts the saved file directly. Its reader exposes a **frame-first view** of the same memory map, without a second file or a copy of the full stack.

```python
from codes.modular.images import ImageReader

frames = ImageReader().read_npy(path).images
first_image = frames[0]
pixel_trace = frames[:, 42, 17]
```

For a complete analysis, pass the file as the source. Inside a CPU allocation with the project environment active, an example for C5 is

```sh
python3 -m codes.modular.main example_1q1b.npy c5-first-block --sensor c5
```

The reader uses the `_1q1b.npy` suffix to resolve the frame axis even when there are exactly 256 frames. Other NPY files default to frames first. For a renamed sequence use `--npy-layout frames-last` or `ImageReader(npy_layout="frames-last")`. Full preparation reads the original file for a checksum and processes bounded pixel batches. The receipt saves the resolved layout for replay.

Use origin `(0, 0)`. The paper C5 block starts at `(256, 256)` and has no pixels in common with this one. Use the [paper replay inputs](../results/paper_tile_replay.md) for a matched reproduction of the published regions. For dual-gain C4, these top rows belong to the first, high-gain plane.

## Recreate or check the arrays

Run [the exporter](../scripts/sequence_stacks.py) from a clean, committed checkout. Follow [processing and accounting](processing.md) to create a fresh experiment, register the CPU allocation, propagate its IDs and collect the receipts. Use the configured interpreter and pass the submission's full Git revision in `RTN_SUBMITTED_COMMIT`. Supply the first-quadrant roots through the private job environment. The example uses four workers with five reserved logical CPUs including the coordinator.

```sh
python3 -m scripts.sequence_stacks --workers 4 --c4 "$C4_ROOT" --c5 "$C5_ROOT"
```

Use a single `--c4` or `--c5` sequence directory for a targeted replay. The camera arguments can be repeated with disjoint directories. The exporter expects the [FEL image formats](phoebe-camera-inventory.md#image-formats-and-dimensions) and the existing `_1q` directory names. It excludes float64 primary averages and reads individual images from a uint16 primary HDU or the image extension following an empty primary.

Each worker reads batches of 64 frames and assembles one array in RAM. Allow 128 KiB per frame for the largest concurrent sequences, plus decoding buffers and overhead. The 10,000-frame array alone takes 1.22 GiB. The worker writes the complete array sequentially to a temporary file in the parent directory. It reopens the array, checks its shape, dtype and length, and hashes every saved pixel in source-frame order. The hash must equal the digest accumulated from the decoded FITS sections. Only then does it publish the array using a hard link that fails if the name is taken. An existing output is checked against its inputs and left intact, including on mismatch. A replay therefore still reads the source frames.

The private run directory under `RESULTS_ROOT/<experiment-uuid>/<run-uuid>/` contains `summary.json` and `stacks.jsonl`. Each successful sequence record includes the ordered filenames and SHA-256 digests of the decoded pixel stream and complete NPY. A failed sequence has an error type. Check the run status and failure count before using a collection. Keep these records and the original FITS data outside Git.

To recheck published files without decoding the FITS collection again, pass that private run directory to the [collection verifier](../scripts/verify_sequence_stacks.py) in a tracked single-CPU allocation. Set `RTN_SUBMITTED_COMMIT` to the verifier's submitted revision. The check compares the stored files with their recorded sizes and digests, then reads each through `ImageReader` and compares its pixel stream with the original FITS pixel digest.

```sh
python3 -m scripts.verify_sequence_stacks "$CONVERSION_RUN"
```
