"""Read physical FITS values and prepare time-contiguous pixel traces."""

from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory

from .runtime import configure_native_environment

configure_native_environment()

import numpy as np
from astropy.io import fits


PAPER_ROI = {'c4': (0, 256, 0, 256), 'c5': (256, 512, 256, 512)}
# C4 notebook offsets and active ends for supported historical sensor layouts.
C4_ACTIVE = {
    (1152, 1152): (0, 752, 400, 1152),
    (1509, 2252): (35, 1509, 50, 2152),
    (754, 1126): (18, 742, 25, 1076),
    (1031, 1551): (4, 1027, 10, 1541),
    (515, 775): (2, 513, 5, 770),
    (4096, 4160): (0, 4096, 0, 4096),
}


def discover_groups(folders):
    """Use legacy .fits selection with a stable lexical frame order."""
    return [sorted(Path(folder).glob('*.fits')) for folder in folders]


def _image_hdu(hdus, camera):
    if camera == 'c5':
        if len(hdus) > 1 and len(getattr(hdus[1], 'shape', ())) == 2:
            hdu = hdus[1]
            if isinstance(hdu, (fits.ImageHDU, fits.CompImageHDU)):
                return hdu
        raise ValueError('C5 requires a two-dimensional image in HDU 1')
    for hdu in hdus:
        if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)) and len(hdu.shape) == 2:
            return hdu
    raise ValueError('C4 requires a two-dimensional image HDU')


def _image_geometry(hdu, camera, plane):
    """Return the supported logical bounds and stored origin for one plane."""
    header = hdu.header
    height, width = hdu.shape
    if 'QUADRANT' in header:
        if header['QUADRANT'] != 1 or header.get('NQPLANE', 1) not in (1, 2):
            raise ValueError('Unsupported FITS crop layout')
        x0, x1 = header['QXSTART'] - 1, header['QXEND']
        y0, y1 = header['QYSTART'] - 1, header['QYEND']
        source_shape = header['ORIGNAX2'], header['ORIGNAX1']
        stored_y = 0
        if header.get('NQPLANE', 1) == 2:
            if camera != 'c4' or plane is None:
                raise ValueError('A stacked C4 crop requires an explicit high or low gain plane')
            if plane == 'low':
                y0, y1 = header['LQYSTART'] - 1, header['LQYEND']
                stored_y = header['QLOOUTY1'] - 1
        elif plane is not None:
            raise ValueError('A gain plane can only be selected for stacked C4 frames')
        if x1 - x0 != width or not 0 <= stored_y < stored_y + y1 - y0 <= height:
            raise ValueError('FITS crop coordinates do not match the stored array')
        return (y0, y1, x0, x1), (stored_y, 0), source_shape

    dual = camera == 'c4' and height == 8192 and width in (4096, 4160)
    if dual:
        if plane is None:
            raise ValueError('A stacked C4 image requires an explicit high or low gain plane')
        y0 = 4096 if plane == 'low' else 0
        return (y0, y0 + 4096, 0, 4096), (y0, 0), (height, width)
    if plane is not None:
        raise ValueError('A gain plane can only be selected for stacked C4 frames')
    bounds = C4_ACTIVE.get(hdu.shape, (0, height, 0, width)) if camera == 'c4' else (0, height, 0, width)
    return bounds, (bounds[0], bounds[2]), (height, width)


def _read_band(filename, camera, plane, rows, columns):
    # memmap=False permits physical BSCALE/BZERO on uncompressed sections as
    # well as compressed sections. Accessing .section leaves .data unloaded.
    with fits.open(filename, memmap=False) as hdus:
        hdu = _image_hdu(hdus, camera)
        (y0, y1, x0, x1), (stored_y, stored_x), shape = _image_geometry(hdu, camera, plane)
        if not (y0 <= rows.start < rows.stop <= y1 and x0 <= columns.start < columns.stop <= x1):
            raise ValueError('The analysis ROI is outside the available FITS image/plane')
        section = hdu.section[
            slice(stored_y + rows.start - y0, stored_y + rows.stop - y0),
            slice(stored_x + columns.start - x0, stored_x + columns.stop - x0),
        ]
        return section, shape


def clip_center(values):
    """Apply Eq. (1) once to a float64 (frames, pixels) work buffer in place."""
    median = np.median(values, axis=0)
    width = 10 * np.std(values, axis=0, ddof=1)
    outside = (values > median + width) | (values < median - width)
    np.copyto(values, median, where=outside)
    np.subtract(values, median, out=values)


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
        # Present the notebook's traditional (frames, rows, columns) view.
        return self.traces.transpose(2, 0, 1)

    def close(self):
        self.directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def prepare_stack(frame_groups, camera, roi=None, *, plane=None, scratch=None, band_rows=None,
                  working_bytes=64 * 1024**2):
    """Read bounded row bands once per frame, then center in bounded pixel blocks.

    ROI coordinates are zero-based source array indices with exclusive stops.
    The returned float64 stack owns a temporary scratch directory. Workers may
    map it read-only while this object is alive.
    """
    if camera not in PAPER_ROI or plane not in (None, 'high', 'low'):
        raise ValueError('Select camera c4 or c5 and, for stacked C4 files, high or low gain')
    frame_groups = [tuple(group) for group in frame_groups]
    if not frame_groups or any(len(group) < 2 for group in frame_groups):
        raise ValueError('Each independent acquisition group requires at least two FITS frames')
    top, bottom, left, right = PAPER_ROI[camera] if roi is None else roi
    height, width = bottom - top, right - left
    if min(top, left) < 0 or height < 1 or width < 1:
        raise ValueError('ROI must specify nonempty, nonnegative source-coordinate intervals')
    band_rows = max(1, 256**2 // width) if band_rows is None else band_rows
    if band_rows < 1 or working_bytes < 1:
        raise ValueError('Row band and memory budget must be positive')
    n_frames = sum(map(len, frame_groups))
    block_size = max(1, working_bytes // (32 * n_frames))
    directory = TemporaryDirectory(prefix='rtn-', dir=scratch)
    workspace = Path(directory.name)
    try:
        staged = 8 * n_frames * height * width
        peak_raw = 8 * max(map(len, frame_groups)) * min(band_rows, height) * width
        if disk_usage(workspace).free < staged + peak_raw:
            raise OSError('Insufficient scratch space for the prepared stack and one raw row band')
        output = np.lib.format.open_memmap(workspace / 'traces.npy', mode='w+', dtype=np.float64,
                                           shape=(height, width, n_frames))
        groups_geometry = [None] * len(frame_groups)
        rms = np.empty((height, width))
        for band_top in range(top, bottom, band_rows):
            band_bottom = min(band_top + band_rows, bottom)
            rows = slice(band_top, band_bottom)
            columns = slice(left, right)
            pixels = (band_bottom - band_top) * width
            band = output[band_top - top:band_bottom - top].reshape(pixels, n_frames)
            offset = 0
            for group_id, group in enumerate(frame_groups):
                raw_file = workspace / 'raw-band.bin'
                for index, filename in enumerate(group):
                    section, source_shape = _read_band(filename, camera, plane, rows, columns)
                    if groups_geometry[group_id] is None:
                        groups_geometry[group_id] = (section.dtype, source_shape)
                    if groups_geometry[group_id] != (section.dtype, source_shape):
                        raise ValueError(f'Acquisition group {group_id + 1} has mixed FITS geometry or encoding')
                    if index == 0:
                        raw = np.memmap(raw_file, mode='w+', shape=(len(group), pixels), dtype=section.dtype)
                    raw[index] = section.reshape(-1)
                del section
                for start in range(0, pixels, block_size):
                    stop = min(start + block_size, pixels)
                    size = stop - start
                    # Preserve the frame-major axis reduction, including a final singleton block.
                    columns_in_buffer = max(size, 2) if height * width > 1 else size
                    values = np.empty((len(group), columns_in_buffer), dtype=np.float64)
                    values[:, :size] = raw[:, start:stop]
                    if columns_in_buffer != size:
                        values[:, size:] = 0
                    clip_center(values)
                    band[start:stop, offset:offset + len(group)] = values[:, :size].T
                del raw, values
                raw_file.unlink()
                offset += len(group)
            band_rms = rms[band_top - top:band_bottom - top].reshape(-1)
            for start in range(0, pixels, block_size):
                stop = min(start + block_size, pixels)
                size = stop - start
                columns_in_buffer = max(size, 2) if height * width > 1 else size
                full_trace_block = np.empty((n_frames, columns_in_buffer), dtype=np.float64)
                full_trace_block[:, :size] = band[start:stop].T
                if columns_in_buffer != size:
                    full_trace_block[:, size:] = 0
                band_rms[start:stop] = np.std(full_trace_block, axis=0)[:size]
        del band
        output.flush()
        del output
        traces = np.load(workspace / 'traces.npy', mmap_mode='r')
        return PreparedStack(directory, traces, rms, (top, left))
    except BaseException:
        directory.cleanup()
        raise
