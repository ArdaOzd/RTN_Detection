"""Read raw frames in acquisition order, before clipping or dither."""

from dataclasses import dataclass
from pathlib import Path

from .archive_paper_tile import restore
from .compare_data import PAPER_TILES, digest
from .npy import npy_layout, open_frames


@dataclass(frozen=True)
class ImageStack:
    raw: Path
    kind: str
    origin: tuple[int, int] | None = None
    manifest: Path | None = None
    tile: Path | None = None
    source_sha256: str | None = None
    layout: str = "frames-first"

    @property
    def images(self):
        """Read-only frame-first view for plotting while the scratch stack is open."""
        return open_frames(self.raw, self.layout)


@dataclass(frozen=True)
class ImageReader:
    """One acquisition per analysis. FITS bounds are in active sensor coordinates."""

    roi: tuple[int, int, int, int] | None = None
    plane: str | None = None
    origin: tuple[int, int] | None = None
    npy_layout: str = "auto"

    def read_npy(self, source):
        """Use an NPY stack directly, without a scratch directory or FITS manifest."""
        source = Path(source)
        if source.suffix.lower() != ".npy" or self.roi is not None or self.plane is not None:
            raise ValueError("Supply an NPY file without FITS ROI or plane settings")
        layout = npy_layout(source, self.npy_layout)
        stack = ImageStack(source, "npy", self.origin if self.origin is not None else (0, 0), layout=layout)
        values = stack.images
        if self.npy_layout == "auto" and layout == "frames-last":
            if values.shape[1:] != (256, 256) or values.dtype.str != "<u2" or tuple(stack.origin) != (0, 0):
                raise ValueError("Expected a uint16 first block (256, 256, frames) at origin (0, 0)")
        return stack

    def read(self, source, sensor, scratch):
        """Use an existing NPY in place, or decode exactly one raw stack in scratch."""
        if sensor not in ("c4", "c5"):
            raise ValueError("Choose c4 or c5")
        source, scratch = Path(source), Path(scratch)
        if source.suffix.lower() == ".npy" and not source.is_dir():
            return self.read_npy(source)
        if self.npy_layout != "auto":
            raise ValueError("An explicit NPY layout requires an NPY file")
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
        raise ValueError("Supply a raw NPY stack, a paper input directory or an ordered FITS manifest")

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
