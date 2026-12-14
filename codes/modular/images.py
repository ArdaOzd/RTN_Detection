"""Read raw frames in acquisition order, before clipping or dither."""

from dataclasses import dataclass
from pathlib import Path

from .archive_paper_tile import restore
from .compare_data import PAPER_TILES, digest


@dataclass(frozen=True)
class ImageStack:
    raw: Path
    kind: str
    origin: tuple[int, int] | None = None
    manifest: Path | None = None
    tile: Path | None = None
    source_sha256: str | None = None

    @property
    def images(self):
        """Read-only frame-first view for plotting while the scratch stack is open."""
        import numpy as np
        return np.load(self.raw, mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True)
class ImageReader:
    """One acquisition per analysis. FITS bounds are in active sensor coordinates."""

    roi: tuple[int, int, int, int] | None = None
    plane: str | None = None
    origin: tuple[int, int] | None = None

    def read(self, source, sensor, scratch):
        """Use an existing NPY in place, or decode exactly one raw stack in scratch."""
        if sensor not in ("c4", "c5"):
            raise ValueError("Choose c4 or c5")
        source, scratch = Path(source), Path(scratch)
        if source.suffix.lower() == ".json" and source.is_file():
            if self.origin is not None:
                raise ValueError("The FITS region determines the origin")
            return self._fits(source, sensor, scratch)
        if self.roi is not None or self.plane is not None:
            raise ValueError("Only FITS manifests accept ROI and plane settings")
        if source.is_dir():
            if self.origin is not None:
                raise ValueError("Paper tiles use the recorded sensor origin")
            if (source / "raw.npy").is_file():
                raw = source / "raw.npy"
                compressed_sha = None
            else:
                raw = scratch / "raw.npy"
                compressed_sha = restore(source, raw)["archive_sha256"]
            return ImageStack(raw, "paper", PAPER_TILES[sensor][1], manifest=source / "frames.jsonl",
                              tile=source / "tile.json", source_sha256=compressed_sha)
        if source.suffix.lower() != ".npy":
            raise ValueError("Supply a raw NPY stack, a paper input directory or an ordered FITS manifest")
        stack = ImageStack(source, "npy", self.origin if self.origin is not None else (0, 0))
        values = stack.images
        if values.ndim != 3 or values.shape[0] < 2 or not values.flags.c_contiguous:
            raise ValueError("Supply a C-order NPY stack with shape (frames, rows, columns)")
        return stack

    def _fits(self, source, sensor, scratch):
        from rtn.data import _read_frames, open_trace_stack, plan_groups, read_manifest

        manifest_sha = digest(source)
        groups = read_manifest(source)
        if len(groups) != 1:
            raise ValueError("Analyze one FITS acquisition at a time to preserve per-group centering")
        plan = plan_groups(groups, sensor, self.roi, plane=self.plane)
        y, x, frames = plan.shape
        raw = scratch / "raw.npy"
        storage = open_trace_stack(raw, (frames, y, x))
        _read_frames(plan, storage.transpose(1, 2, 0), slice(0, y))
        storage.flush()
        del storage
        if digest(source) != manifest_sha:
            raise ValueError("The ordered FITS manifest changed during ingest")
        return ImageStack(raw, "fits", plan.origin, source_sha256=manifest_sha)
