"""Share verified screen and histogram arrays within one analyzer or study."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from io import BytesIO

import numpy as np

from .compare_data import digest


_SCREEN_KEYS = ("coords", "sensor_coords", "split", "centered_median")
_MAX_ARCHIVES = 4  # One screen and one histogram per camera.
_MAX_BYTES = 128 * 1024**2
_cache = ContextVar("prepared_archives", default=None)


@contextmanager
def reuse_prepared():
    """Nested analyzer runs share the outer scope's bounded cache."""
    if _cache.get() is not None:
        yield
        return
    cache = OrderedDict()
    token = _cache.set(cache)
    try:
        yield
    finally:
        cache.clear()
        _cache.reset(token)


def _nbytes(arrays):
    return sum(array.nbytes for array in arrays.values())


def _read(path, expected, error):
    cache = _cache.get()
    key = path.name, expected
    if cache is not None and key in cache:
        if digest(path) != expected:
            raise ValueError(error)
        arrays = cache[key]
        cache.move_to_end(key)
    else:
        # Decode the exact bytes checked, even if the file is replaced concurrently.
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(error)
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            keys = _SCREEN_KEYS if path.name == "screen.npz" else archive.files
            arrays = {name: archive[name] for name in keys}
        size = _nbytes(arrays)
        if cache is not None and size <= _MAX_BYTES:
            while len(cache) >= _MAX_ARCHIVES or size + sum(map(_nbytes, cache.values())) > _MAX_BYTES:
                cache.popitem(last=False)
            cache[key] = arrays
    # Fresh views also isolate callers' changes to array shapes and dictionary keys.
    return {name: np.asarray(memoryview(array).toreadonly()) for name, array in arrays.items()}


def read_prepared(prepared, source, *, error="Prepared data does not match its saved digest"):
    """Verify both SHA-256 digests on every call, including cache hits."""
    hashes = source["artifact_sha256"]
    screen = _read(prepared / "screen.npz", hashes["screen.npz"], error)
    hist = _read(prepared / "hist.npz", hashes["hist.npz"], error)
    return screen, hist
