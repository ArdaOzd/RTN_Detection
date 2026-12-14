"""Read-only views of frame-first and frame-last NPY stacks."""


def npy_layout(path, requested="auto"):
    """Resolve the storage convention without guessing from ambiguous dimensions."""
    if requested == "auto":
        return "frames-last" if path.name.lower().endswith("_1q1b.npy") else "frames-first"
    if requested not in ("frames-first", "frames-last"):
        raise ValueError("Choose auto, frames-first or frames-last for NPY input")
    return requested


def open_frames(path, layout):
    """Map either on-disk order into a read-only (frame, row, column) view."""
    import numpy as np

    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(values, np.ndarray) or values.ndim != 3 or min(values.shape) < 1:
        raise ValueError("Supply a nonempty three-dimensional NPY stack")
    if values.dtype.kind not in "iuf" or not values.flags.c_contiguous:
        raise ValueError("Raw stack must be C-order with real numerical values")
    if npy_layout(path, layout) == "frames-last":
        values = np.moveaxis(values, -1, 0)
    if len(values) < 2:
        raise ValueError("A stack requires at least two frames")
    return values
