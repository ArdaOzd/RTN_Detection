"""Plot RTN data and stored fits without running an analysis stage."""

import hashlib
import json
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from os import PathLike
from pathlib import Path


_PATH = (str, PathLike)
_COORDS = {"local": "coords", "sensor": "sensor_coords"}
_COUNTS = {"all": "counts", "train": "train_counts", "test": "test_counts"}
_COMPONENTS = {3: ("Central", "Left", "Right"),
               5: ("Central", "Inner left", "Inner right", "Outer left", "Outer right")}


@dataclass(frozen=True)
class RTNVisualizer:
    """Create plots on supplied axes or return new axes without showing them."""

    figsize: tuple[float, float] = (8, 4.5)
    dpi: int = 120
    cmap: str = "viridis"
    normalization: str = "counts"
    show_components: bool = True
    curve_points: int = 512

    def __post_init__(self):
        if self.normalization not in {"counts", "density"} or self.curve_points < 2:
            raise ValueError("Choose counts or density and at least two curve points")

    def _axes(self, ax):
        if ax is None:
            from matplotlib import pyplot as plt

            _, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi, layout="constrained")
        return ax

    def _image(self, values, origin, title, units, ax, vmin=None, vmax=None):
        if values.ndim != 2 or not values.size:
            raise ValueError("An image must be a nonempty two-dimensional array")
        rows, cols = values.shape
        top, left = origin
        ax = self._axes(ax)
        artist = ax.imshow(values, cmap=self.cmap, origin="upper", interpolation="nearest",
                           extent=(left - .5, left + cols - .5, top + rows - .5, top - .5),
                           vmin=vmin, vmax=vmax)
        ax.figure.colorbar(artist, ax=ax, label=units)
        ax.set(xlabel="Column", ylabel="Row", title=title)
        return ax

    def plot_image(self, source, *, frame=0, origin=None, camera=None, roi=None,
                   plane=None, hdu=None, vmin=None, vmax=None, ax=None):
        """Plot a 2D image, a mapped stack frame, or one physical FITS image.

        FITS ROI bounds are (top, bottom, left, right), in the stored array
        by default or in analysis coordinates when a camera is provided.
        For an ingested raw.npy, tile.json supplies the sensor origin if present.
        """
        path = Path(source) if isinstance(source, _PATH) else None
        if path is not None and path.suffix.lower() != ".npy":
            if frame != 0:
                raise ValueError("A FITS source supplies one frame")
            image, source_origin = _fits_image(path, camera, roi, plane, hdu)
        else:
            if any(option is not None for option in (camera, roi, plane, hdu)):
                raise ValueError("FITS layout options require a FITS source")
            values, source_origin = _array(source)
            if values.ndim == 3:
                if not 0 <= frame < len(values):
                    raise ValueError("Frame index lies outside the stack")
                image = values[frame]
            else:
                if frame != 0:
                    raise ValueError("A two-dimensional image supplies one frame")
                image = values
        return self._image(image, source_origin if origin is None else origin, f"Frame {frame}",
                           "ADU", ax, vmin, vmax)

    def plot_trace(self, source, *, pixel=None, origin=None, ax=None):
        """Plot a 1D trace or one pixel of a frame-first array or mapped NPY stack.

        If the stack has a sensor origin, pixel uses sensor coordinates.
        """
        values = _trace(source, pixel, origin)
        ax = self._axes(ax)
        ax.plot(values)
        ax.set(xlabel="Frame index", ylabel="ADU", title="Pixel trace")
        return ax

    def plot_screen(self, source, *, field="ad", coordinates="local", ax=None):
        """Plot one grid saved in screen.npz, optionally at its sensor origin."""
        _coordinate_key(coordinates)
        with _archive(source, "screen.npz") as screen:
            values = screen.get(field)
            if values is None:
                raise ValueError("Screen field is unavailable")
            origin = (0, 0) if coordinates == "local" else _screen_origin(screen, _metadata(source))
        return self._image(values, origin, field.replace("_", " "), None, ax)

    def _histogram(self, edges, counts, *, xlabel, ax):
        import numpy as np

        total = counts.sum(dtype=np.float64)
        if not len(counts) or not np.isfinite(total) or total <= 0 or np.any(counts < 0):
            raise ValueError("The histogram contains no valid observations")
        values = counts if self.normalization == "counts" else counts / (total * np.diff(edges))
        ax = self._axes(ax)
        ax.stairs(values, edges, fill=True, alpha=.25, label="Observed")
        ax.set(xlabel=xlabel, ylabel="Counts per bin" if self.normalization == "counts" else "Density (1/ADU)")
        return ax, total

    def plot_histogram(self, source, *, pixel=None, coordinates="local", population=None,
                       split="all", screen=None, ax=None):
        """Plot a trace, a prepared directory, or packed histograms with their screen.

        Prepared directories default to all pixels for the full-frame split
        and to candidate pixels for the train and test splits. With a packed
        archive alone, a single stored histogram can be plotted without a pixel.
        """
        import numpy as np

        _coordinate_key(coordinates)
        path = Path(source) if isinstance(source, _PATH) else None
        if isinstance(source, Mapping) or (path is not None and (path.is_dir() or path.suffix == ".npz")):
            edges, counts = _packed_histogram(source, pixel, coordinates, population, split, screen)
            xlabel = "Centered signal (ADU)"
        else:
            from .compare_data import make_histogram

            if split != "all" or population is not None or screen is not None:
                raise ValueError("Population and split options require prepared histograms")
            trace = np.asarray(_trace(source, pixel, (0, 0) if coordinates == "local" else None),
                               dtype=np.float64)
            if not np.isfinite(trace).all():
                raise ValueError("A raw histogram requires finite observations")
            left, counts, _ = make_histogram(trace)
            edges = left - .5 + np.arange(len(counts) + 1)
            xlabel = "Signal (ADU)"
        ax, _ = self._histogram(edges, counts, xlabel=xlabel, ax=ax)
        return ax

    def plot_fit(self, prepared, fits, *, pixel=None, coordinates="local", family=None,
                 selection="final", split=None, screen=None, ax=None):
        """Overlay a stored fit on its data, with optional component curves.

        Supply a prepared directory or packed candidate histogram archive and
        a fits.npz archive or fit directory. Pixel is zero-based (row, column).
        If split is omitted, use the saved fitting split or all observations.
        For a legacy rtn result dictionary or decoded JSONL record, supply the
        original fitted trace in place of prepared and a model name as family.
        """
        import numpy as np

        from .common_fit import PARAMETER_NAMES

        weight_scale = 1.0
        coordinate_key = _coordinate_key(coordinates)
        if isinstance(fits, Mapping) and "best_model" in fits:
            from rtn.fit import _legacy_histogram

            trace = np.asarray(_trace(prepared, pixel, (0, 0) if coordinates == "local" else None),
                               dtype=np.float64)
            if not np.isfinite(trace).all() or np.min(trace) == np.max(trace):
                raise ValueError("A legacy fit requires the finite, nonconstant trace used for fitting")
            edges, counts = _legacy_histogram(trace)
            model, numeric_family, params, weight_scale = _legacy_model(fits, family)
            xlabel, selected_split = "Signal (ADU)", "all"
            if split not in (None, "all"):
                raise ValueError("Frame splits require prepared histograms")
        else:
            if selection not in {"initial", "bic", "final"}:
                raise ValueError("Choose initial, bic or final fit selection")
            with _archive(fits, "fits.npz") as archive:
                coords = archive[coordinate_key]
                row = _pixel_index(coords, pixel)
                numeric_family = int(archive[f"{selection}_class"][row]) if family is None else family
                params_key = f"g{numeric_family}_params"
                if numeric_family not in PARAMETER_NAMES or params_key not in archive:
                    raise ValueError("Requested fit family is unavailable for this pixel")
                params = archive[params_key][row]
                candidate = int(archive["candidate_index"][row])
                fit_pixel = coords[row]
            metadata = _metadata(fits)
            prepared_info = _metadata_file(prepared)
            expected = metadata.get("prepared_metadata_sha256")
            if expected and prepared_info is not None and prepared_info.is_file():
                if hashlib.sha256(prepared_info.read_bytes()).hexdigest() != expected:
                    raise ValueError("The fit archive was saved with different prepared data")
            selected_split = metadata.get("fit_split", "all") if split is None else split
            edges, counts = _packed_histogram(prepared, fit_pixel, coordinates, "candidates",
                                              selected_split, screen, candidate=candidate)
            model, xlabel = f"{numeric_family}G", "Centered signal (ADU)"

        return self.plot_binned(counts, edges, params=params, family=numeric_family, ax=ax,
                                label=model, split=selected_split, xlabel=xlabel, weight_scale=weight_scale)

    def plot_binned(self, counts, edges, *, params=None, family=None, ax=None,
                    label=None, split="all", xlabel="Signal (ADU)", weight_scale=1.0):
        """Plot a NumPy histogram and optional parameters from one solver row."""
        import numpy as np
        from .common_fit import PARAMETER_NAMES, _basis

        counts, edges = np.asarray(counts), np.asarray(edges)
        if (counts.ndim != 1 or not counts.size or edges.shape != (len(counts) + 1,)
                or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0)):
            raise ValueError("Supply one increasing bin edge beyond the number of counts")
        if params is None:
            return self._histogram(edges, counts, xlabel=xlabel, ax=ax)[0]
        if self.normalization == "counts" and not np.allclose(np.diff(edges), edges[1] - edges[0]):
            raise ValueError("Use density normalization to overlay a fit on unequal bins")
        numeric_family = family
        model, selected_split = label or f"{family}G", split
        params = np.asarray(params, dtype=np.float64)
        if (numeric_family not in PARAMETER_NAMES or params.shape != (len(PARAMETER_NAMES[numeric_family]),) or
                not np.isfinite(params).all() or params[-1] <= 0 or not np.isfinite(weight_scale)):
            raise ValueError("Requested fit has no finite parameters with a positive width")
        ax, total = self._histogram(edges, counts, xlabel=xlabel, ax=ax)
        x = np.linspace(edges[0], edges[-1], self.curve_points)
        _, profiles, weights, _ = _basis(x, params, numeric_family)
        scale = total * (edges[1] - edges[0]) if self.normalization == "counts" else 1.0
        contributions = profiles * weights * (scale * weight_scale)
        ax.plot(x, contributions.sum(axis=1), color="black", label=f"{model} fit")
        if self.show_components and numeric_family > 1:
            for index in np.flatnonzero(weights):
                ax.plot(x, contributions[:, index], linestyle="--", label=_COMPONENTS[numeric_family][index])
        ax.set_title(f"Fit overlay ({selected_split} frames)")
        ax.legend()
        return ax


def _metadata_file(source):
    if isinstance(source, _PATH):
        path = Path(source)
        return (path if path.is_dir() else path.parent) / "metadata.json"
    return None


def _metadata(source):
    path = _metadata_file(source)
    return json.loads(path.read_text()) if path is not None and path.is_file() else {}


def _array(source):
    import numpy as np
    from .npy import npy_layout

    if isinstance(source, _PATH):
        path = Path(source)
        if path.suffix.lower() != ".npy":
            raise ValueError("An array file must use the NPY format")
        if npy_layout(path) == "frames-last":
            from .images import ImageReader

            stack = ImageReader().read_npy(path)
            return stack.images, stack.origin
        metadata = path.with_name("tile.json")
        origin = (0, 0)
        if path.name == "raw.npy" and metadata.is_file():
            origin = json.loads(metadata.read_text()).get("active_origin_yx", origin)
        return np.load(path, mmap_mode="r", allow_pickle=False), origin
    return np.asarray(getattr(source, "images", source)), getattr(source, "origin", (0, 0))


def _trace(source, pixel, origin):
    values, source_origin = _array(source)
    if values.ndim == 3 and pixel is not None:
        top, left = source_origin if origin is None else origin
        row, col = pixel[0] - top, pixel[1] - left
        if not 0 <= row < values.shape[1] or not 0 <= col < values.shape[2]:
            raise ValueError("Pixel lies outside the stack")
        values = values[:, row, col]
    if values.ndim != 1 or not values.size:
        raise ValueError("Supply a nonempty trace or a frame-first stack and a pixel")
    return values


def _fits_image(path, camera, roi, plane, extension):
    from astropy.io import fits
    from rtn.data import PAPER_ROI, _image_hdu, _stored_window

    if camera not in (None, *PAPER_ROI) or plane not in (None, "high", "low"):
        raise ValueError("Choose a supported FITS camera and gain plane")
    if plane is not None and camera != "c4":
        raise ValueError("Gain plane selection requires C4 geometry")
    with fits.open(path, memmap=False) as hdus:
        hdu = _image_hdu(hdus, camera or "c4") if extension is None else hdus[extension]
        if len(getattr(hdu, "shape", ())) != 2:
            raise ValueError("FITS image HDU must be two-dimensional")
        if roi is None and plane is None:
            return hdu.section[:, :], (0, 0)
        roi = PAPER_ROI[camera] if roi is None else roi
        top, bottom, left, right = roi
        if camera is not None:
            (y0, y1, x0, x1), _ = _stored_window(hdu, camera, plane, roi)
        else:
            y0, y1, x0, x1 = roi
            if not 0 <= y0 < y1 <= hdu.shape[0] or not 0 <= x0 < x1 <= hdu.shape[1]:
                raise ValueError("FITS ROI lies outside the image")
        return hdu.section[y0:y1, x0:x1], (top, left)


@contextmanager
def _archive(source, member):
    import numpy as np

    if isinstance(source, Mapping):
        yield source
    else:
        path = Path(source)
        path = path / member if path.is_dir() else path
        with np.load(path, allow_pickle=False) as archive:
            yield archive


def _coordinate_key(coordinates):
    if coordinates not in _COORDS:
        raise ValueError("Choose local or sensor coordinates")
    return _COORDS[coordinates]


def _pixel_index(coords, pixel):
    import numpy as np

    if pixel is None and len(coords) == 1:
        return 0
    if pixel is None:
        raise ValueError("Select a pixel as (row, column)")
    matches = np.flatnonzero(np.all(coords == pixel, axis=1))
    if len(matches) != 1:
        raise ValueError("Pixel does not identify a unique stored row")
    return int(matches[0])


def _screen_origin(screen, metadata):
    if "origin" in metadata:
        return metadata["origin"]
    coords = screen["coords"]
    if not len(coords):
        raise ValueError("Sensor origin requires preparation metadata or a saved candidate coordinate")
    return screen["sensor_coords"][0] - coords[0]


def _packed_histogram(source, pixel, coordinates, population, split, screen_source, *, candidate=None):
    import numpy as np

    if split not in _COUNTS or population not in {None, "all", "candidates"}:
        raise ValueError("Choose an available pixel population and frame split")
    path = Path(source) if isinstance(source, _PATH) else None
    if population is None and path is not None and path.is_dir():
        population = "all" if split == "all" else "candidates"
    filename = "all_hist.npz" if population == "all" else "hist.npz"
    with _archive(source, filename) as hist:
        if population is None:
            population = "candidates" if "train_counts" in hist else "all"
        offsets = hist["offsets"]
        sizes = len(offsets) - 1
        if pixel is None and sizes == 1:
            index = 0
        else:
            if screen_source is None and path is not None:
                screen_source = path if path.is_dir() else path.with_name("screen.npz")
            if screen_source is None:
                raise ValueError("Pixel lookup requires screen.npz or an in-memory screen mapping")
            with _archive(screen_source, "screen.npz") as screen:
                if population == "candidates":
                    coords = screen[_coordinate_key(coordinates)]
                    if len(coords) != sizes:
                        raise ValueError("Histogram rows do not match the screened candidates")
                    index = _pixel_index(coords, pixel) if candidate is None else candidate
                    if not 0 <= index < len(coords) or not np.array_equal(coords[index], pixel):
                        raise ValueError("The fit candidate index does not match the prepared coordinates")
                else:
                    if pixel is None:
                        raise ValueError("Select a pixel as (row, column)")
                    shape = screen["candidate_mask"].shape
                    if np.prod(shape) != sizes:
                        raise ValueError("Histogram rows do not match the screen grid")
                    origin = (0, 0) if coordinates == "local" else _screen_origin(screen, _metadata(screen_source))
                    local = tuple(pixel[i] - origin[i] for i in range(2))
                    index = np.ravel_multi_index(local, shape)
        if not 0 <= index < sizes:
            raise ValueError("Pixel lies outside the packed histogram rows")
        start, stop = offsets[index:index + 2]
        key = _COUNTS[split]
        if key not in hist:
            raise ValueError("Requested frame split is unavailable for this histogram")
        counts = hist[key][start:stop]
        if not len(counts):
            raise ValueError("The selected pixel has no valid histogram")
        edges = hist["left_center"][index] - .5 + np.arange(len(counts) + 1)
        return edges, counts


def _legacy_model(record, family):
    import numpy as np

    name = record["best_model"] if family is None else family
    if name not in ("1g", "2g", "2g_pos", "2g_neg", "3g", "5g"):
        raise ValueError("Requested legacy fit is unavailable")
    if "alternatives" in record:
        params = record["alternatives"].get(name, {}).get("parameters")
    else:
        result = record.get(name)
        params = result[0] if result is not None else None
    if params is None:
        raise ValueError("Requested legacy fit is unavailable")
    if name == "1g":
        weight, center, sigma = np.asarray(params, dtype=np.float64)
        return name, 1, [center, sigma], weight
    if name in ("2g_pos", "2g_neg"):
        weight, center, shift, sigma = params
        sides = (0, 1 - weight) if name == "2g_pos" else (1 - weight, 0)
        return name, 3, np.array([*sides, center, shift, sigma]), 1.0
    return name, 5 if name == "5g" else 3, params, 1.0
