"""Read physical FITS values and prepare time-contiguous pixel traces."""

import errno
import json
import os
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory

import numpy as np
from astropy import __version__ as ASTROPY_VERSION
from astropy.io import fits


PAPER_ROI = {'c4': (0, 256, 0, 256), 'c5': (256, 512, 256, 512)}
# Bounds in the original C4 array before applying the analysis ROI.
C4_ACTIVE = {
    (1152, 1152): (0, 752, 400, 1152),
    (1509, 2252): (35, 1509, 50, 2152),
    (754, 1126): (18, 754, 25, 1076),
    (1031, 1551): (4, 1027, 10, 1541),
    (515, 775): (2, 513, 5, 770),
    (4096, 4160): (0, 4096, 0, 4096),
}
_DUAL_C4 = ((8192, 4096), (8192, 4160))
_WORKING_BYTES = 64 * 1024**2
_FLOAT_BYTES = np.dtype(np.float64).itemsize
_LEGACY_RICE_HEADERS = ASTROPY_VERSION.split('.', 1)[0] == '6'


def read_manifest(path):
    """Read ordered FITS path groups, relative to the manifest where needed."""
    path = Path(path)
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        raise ValueError('Cannot read the ordered JSON FITS manifest') from None
    if not isinstance(manifest, list) or not manifest or any(
        not isinstance(group, list) or not group or
        any(not isinstance(filename, str) or not filename for filename in group)
        for group in manifest
    ):
        raise ValueError('Expected a nonempty JSON array of nonempty arrays of FITS paths')
    return [[path.parent / filename for filename in group] for group in manifest]


def discover_groups(folders):
    """Preserve the notebooks' glob order and exclude hidden FITS files."""
    groups = []
    for index, folder in enumerate(folders, 1):
        folder = Path(folder)
        if not folder.is_dir():
            raise ValueError(f'Acquisition directory {index} is unavailable')
        groups.append([folder / filename for filename in glob('*.fits', root_dir=folder)])
    return groups


class _LayoutError(ValueError):
    """Invalid or unsupported FITS layout with a path-free diagnostic."""


def _image_hdu(hdus, camera):
    if camera == 'c5':
        try:
            hdu = hdus[1]
        except IndexError:
            raise _LayoutError('C5 requires a two-dimensional image in HDU 1') from None
        if isinstance(hdu, (fits.ImageHDU, fits.CompImageHDU)) and len(hdu.shape) == 2:
            return hdu
        raise _LayoutError('C5 requires a two-dimensional image in HDU 1')
    for hdu in hdus:
        if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)) and len(hdu.shape) == 2:
            return hdu
    raise _LayoutError('C4 requires a two-dimensional image HDU')


def _active_bounds(source_shape, camera, plane):
    height, width = source_shape
    if camera == 'c4' and source_shape in _DUAL_C4:
        start = 4096 if plane == 'low' else 0
        return start, start + 4096, 0, 4096
    if plane is not None:
        raise _LayoutError('A gain plane can only be selected for stacked C4 frames')
    if camera == 'c4':
        return C4_ACTIVE.get(source_shape, (0, height, 0, width))
    return 0, height, 0, width


def _geometry_header(hdu):
    # Astropy 6's RICE table retains the custom RTN crop cards verbatim. It
    # lazily builds the logical image header by copying and renaming reserved
    # FITS cards. Only inspect the custom cards here, and keep section decoding
    # on the regular API. Other layouts and releases use the public header.
    if _LEGACY_RICE_HEADERS and isinstance(hdu, fits.CompImageHDU) and isinstance(hdu, fits.BinTableHDU):
        physical = getattr(hdu, '_header', None)
        if isinstance(physical, fits.Header) and physical.get('ZIMAGE') is True and physical.get('ZCMPTYPE') == 'RICE_1':
            return physical
    return hdu.header


def _crop_bounds(header, shape, camera, plane, source_shape):
    height, width = shape
    n_planes = header.get('NQPLANE', 1)
    if header['QUADRANT'] != 1 or n_planes not in (1, 2):
        raise _LayoutError('Unsupported FITS crop layout')
    if n_planes == 2 and (camera != 'c4' or source_shape not in _DUAL_C4):
        raise _LayoutError('A two-plane FITS crop requires a stacked C4 source')
    x0, x1 = header['QXSTART'] - 1, header['QXEND']
    if n_planes == 2 and plane == 'low':
        y0, y1 = header['LQYSTART'] - 1, header['LQYEND']
        stored_y = header['QLOOUTY1'] - 1
        stored_end = header.get('QLOOUTY2', stored_y + y1 - y0)
        valid_gain = 4096 <= y0 < y1 <= 8192
    else:
        y0, y1 = header['QYSTART'] - 1, header['QYEND']
        stored_y = header.get('QHIOUTY1', 1) - 1 if n_planes == 2 else 0
        stored_end = header.get('QHIOUTY2', stored_y + y1 - y0) if n_planes == 2 else height
        valid_gain = n_planes == 1 or 0 <= y0 < y1 <= 4096

    if not (
        0 <= x0 < x1 <= source_shape[1] and x1 - x0 == width
        and 0 <= y0 < y1 <= source_shape[0] and valid_gain
        and 0 <= stored_y < stored_end <= height and stored_end - stored_y == y1 - y0
    ):
        raise _LayoutError('FITS crop coordinates do not match the stored array')
    return (y0, y1, x0, x1), (stored_y, 0)


def _stored_window(hdu, camera, plane, roi):
    """Return local section bounds for an ROI in the camera's analysis coordinates."""
    header = _geometry_header(hdu)
    if 'QUADRANT' in header:
        original = header['ORIGNAX2'], header['ORIGNAX1']
        available, (stored_y, stored_x) = _crop_bounds(header, hdu.shape, camera, plane, original)
    else:
        original = hdu.shape
        available = 0, original[0], 0, original[1]
        stored_y, stored_x = 0, 0

    ay0, ay1, ax0, ax1 = _active_bounds(original, camera, plane)
    y0, y1, x0, x1 = roi
    y0, y1, x0, x1 = y0 + ay0, y1 + ay0, x0 + ax0, x1 + ax0
    cy0, cy1, cx0, cx1 = available
    if not (
        ay0 <= y0 < y1 <= ay1 and ax0 <= x0 < x1 <= ax1
        and cy0 <= y0 < y1 <= cy1 and cx0 <= x0 < x1 <= cx1
    ):
        raise _LayoutError('The analysis ROI is outside the available FITS image/plane')
    return (
        stored_y + y0 - cy0, stored_y + y1 - cy0,
        stored_x + x0 - cx0, stored_x + x1 - cx0,
    ), original


@dataclass(frozen=True)
class StackPlan:
    frame_groups: tuple
    camera: str
    plane: str | None
    roi: tuple[int, int, int, int]
    shape: tuple[int, int, int]
    band_rows: int
    working_bytes: int

    @property
    def origin(self):
        return self.roi[0], self.roi[2]


def plan_groups(frame_groups, camera, roi=None, *, plane=None, band_rows=None,
                working_bytes=_WORKING_BYTES):
    """Normalize ordered groups and bounds without opening any FITS files.

    C4 ROI indices are relative to the overscan-trimmed active gain plane.
    Unspecified gain selects the first/high stacked C4 plane. C5 ROI indices
    refer to the source array in HDU 1, including its archived overscan origin.
    """
    if camera not in PAPER_ROI or plane not in (None, 'high', 'low'):
        raise ValueError('Select camera c4 or c5 and, for stacked C4 files, high or low gain')
    if camera == 'c5' and plane is not None:
        raise ValueError('A gain plane can only be selected for stacked C4 frames')
    frame_groups = tuple(tuple(group) for group in frame_groups)
    if not frame_groups or any(len(group) < 2 for group in frame_groups):
        raise ValueError('Each independent acquisition group requires at least two FITS frames')
    top, bottom, left, right = PAPER_ROI[camera] if roi is None else roi
    height, width = bottom - top, right - left
    if min(top, left) < 0 or height < 1 or width < 1:
        raise ValueError('ROI must specify nonempty, nonnegative half-open intervals')
    if band_rows is None:
        band_rows = max(1, 256**2 // width)
    if band_rows < 1 or working_bytes < 1:
        raise ValueError('Row band and memory budget must be positive')
    return StackPlan(frame_groups, camera, plane, (top, bottom, left, right),
                     (height, width, sum(map(len, frame_groups))), band_rows, working_bytes)


def _read_frames(plan, traces, rows):
    """Read each FITS frame once and populate bounded, contiguous frame stripes."""
    width = plan.shape[1]
    height = rows.stop - rows.start
    frame_bytes = height * width * _FLOAT_BYTES
    stripe_size = max(1, min(plan.shape[2], plan.working_bytes // (2 * frame_bytes)))
    # Hold a small set of frames in RAM to avoid faulting nearly every trace
    # page for each frame. Very wide sections fall back to writing directly.
    buffer = np.empty((stripe_size, height, width), dtype=np.float64) if stripe_size > 1 else None
    # Astropy can hold both row pieces and their combined section during a read.
    section_rows = min(plan.band_rows, max(1, plan.working_bytes // (4 * _FLOAT_BYTES * width)))
    offset = 0
    buffered = 0
    for group_index, group in enumerate(plan.frame_groups, 1):
        expected_shape = None
        for frame_index, filename in enumerate(group, 1):
            try:
                # The scaled physical values of FITS sections require memmap=False.
                with fits.open(filename, memmap=False) as hdus:
                    hdu = _image_hdu(hdus, plan.camera)
                    window, source_shape = _stored_window(hdu, plan.camera, plan.plane, plan.roi)
                    if expected_shape is None:
                        expected_shape = source_shape
                    if source_shape != expected_shape:
                        raise _LayoutError('Acquisition group has mixed FITS geometry')
                    stored_top, _, left, right = window
                    target = buffer[buffered] if buffer is not None else traces[:, :, offset]
                    for start in range(rows.start, rows.stop, section_rows):
                        stop = min(start + section_rows, rows.stop)
                        section = hdu.section[stored_top + start:stored_top + stop, left:right]
                        target[start - rows.start:stop - rows.start] = section
            except _LayoutError as error:
                raise ValueError(f'Acquisition group {group_index}, frame {frame_index}: {error}') from None
            except (OSError, ValueError, IndexError, KeyError, TypeError):
                raise ValueError(
                    f'Cannot read FITS or crop metadata in acquisition group {group_index}, frame {frame_index}'
                ) from None
            offset += 1
            if buffer is not None:
                buffered += 1
                if buffered == stripe_size or offset == plan.shape[2]:
                    traces[:, :, offset - buffered:offset] = buffer[:buffered].transpose(1, 2, 0)
                    buffered = 0


def clip_center(values):
    """Apply Eq. (1) once to a float64 (frames, pixels) work buffer in place."""
    median = np.median(values, axis=0)
    width = 10 * np.std(values, axis=0, ddof=1)
    outside = (values > median + width) | (values < median - width)
    np.copyto(values, median, where=outside)
    np.subtract(values, median, out=values)


def _center_traces(plan, traces):
    trace_rows = traces.reshape(-1, plan.shape[2])
    rms = np.empty(len(trace_rows), dtype=np.float64)
    block_size = max(1, plan.working_bytes // (4 * _FLOAT_BYTES * plan.shape[2]))
    for start in range(0, len(trace_rows), block_size):
        rows = trace_rows[start:start + block_size]
        count, n_frames = rows.shape
        # A final singleton must retain the frame-major strided axis reduction.
        # A genuinely single-pixel analysis instead had a contiguous frame axis.
        columns = max(count, 2) if plan.shape[0] * plan.shape[1] > 1 else count
        values = np.empty((n_frames, columns), dtype=np.float64)
        values[:, :count] = rows.T
        values[:, count:] = 0
        frame_start = 0
        for group in plan.frame_groups:
            series = values[frame_start:frame_start + len(group)]
            clip_center(series)
            frame_start += len(group)
        rows[:] = values[:, :count].T
        rms[start:start + count] = np.std(values, axis=0)[:count]
    return rms.reshape(traces.shape[:2])


def load_centered_band(plan, rows, out=None):
    """Read a half-open ROI-relative row slice into a band and return traces and RMS.

    The output may be a caller-owned writable C-order float64 array or mapping.
    The band reserves no additional raw scratch file during centering.
    """
    start = 0 if rows.start is None else rows.start
    stop = plan.shape[0] if rows.stop is None else rows.stop
    if rows.step not in (None, 1) or not 0 <= start < stop <= plan.shape[0]:
        raise ValueError('Band must specify a nonempty range of rows within the ROI')
    shape = stop - start, *plan.shape[1:]
    if out is None:
        out = np.empty(shape, dtype=np.float64)
    if out.shape != shape or out.dtype != np.float64 or not out.flags.c_contiguous or not out.flags.writeable:
        raise ValueError('Band output must be writable and C-contiguous float64 with matching dimensions')
    _read_frames(plan, out, slice(start, stop))
    return out, _center_traces(plan, out)


class PreparedStack:
    def __init__(self, directory, traces, rms, origin):
        self.directory = directory
        self.traces = traces
        self.rms = rms
        self.origin = origin

    @property
    def filename(self):
        return Path(self.directory.name) / 'traces.npy'

    @property
    def images(self):
        """Present the notebook's traditional (frames, rows, columns) view."""
        return self.traces.transpose(2, 0, 1)

    def close(self):
        self.directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_trace_stack(filename, shape):
    """Create and reserve writable NumPy scratch storage where supported."""
    traces = np.lib.format.open_memmap(filename, mode='w+', dtype=np.float64, shape=shape)
    if hasattr(os, 'posix_fallocate'):
        try:
            with filename.open('r+b') as file:
                os.posix_fallocate(file.fileno(), 0, filename.stat().st_size)
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise OSError(error.errno, 'Could not reserve RTN trace scratch') from None
    return traces


def prepare_stack(frame_groups, camera, roi=None, *, plane=None, scratch=None, band_rows=None,
                  working_bytes=_WORKING_BYTES):
    """Use one disk stack and one open per FITS frame for a retained analysis.

    Workers can map the centered float64 stack read-only while this object is
    alive. Its ROI and gain convention are documented by plan_groups.
    """
    plan = plan_groups(frame_groups, camera, roi, plane=plane, band_rows=band_rows,
                       working_bytes=working_bytes)
    directory = TemporaryDirectory(prefix='rtn-', dir=scratch)
    workspace = Path(directory.name)
    try:
        staged = _FLOAT_BYTES * plan.shape[0] * plan.shape[1] * plan.shape[2]
        if disk_usage(workspace).free < staged + 4096:
            raise OSError('Insufficient scratch space for the prepared stack')
        output = open_trace_stack(workspace / 'traces.npy', plan.shape)
        _, rms = load_centered_band(plan, slice(None), out=output)
        output.flush()
        del output
        traces = np.load(workspace / 'traces.npy', mmap_mode='r')
        return PreparedStack(directory, traces, rms, plan.origin)
    except BaseException:
        directory.cleanup()
        raise
