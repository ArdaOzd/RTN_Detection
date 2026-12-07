"""Regression coverage for retained FITS reads and shared band geometry."""

import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.io.fits.hdu.image import Section

from rtn.data import (
    _center_traces,
    _geometry_header,
    _stored_window,
    discover_groups,
    load_centered_band,
    plan_groups,
    prepare_stack,
    read_manifest,
)


def reference(values, splits=()):
    centered = []
    for group in np.split(np.asarray(values, dtype=np.float64), splits, axis=0):
        median = np.median(group, axis=0)
        width = 10 * np.std(group, axis=0, ddof=1)
        clipped = np.where((group < median - width) | (group > median + width), median, group)
        centered.append(clipped - median)
    return np.concatenate(centered)


class DataTests(TestCase):
    def test_discovery_and_manifest_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('second.fits', 'first.fits', '.hidden.fits', 'ignore.fit'):
                (root / name).touch()
            self.assertCountEqual([path.name for path in discover_groups([root])[0]],
                                  ['second.fits', 'first.fits'])
            with self.assertRaisesRegex(ValueError, 'directory 2 is unavailable'):
                discover_groups([root, root / 'missing'])
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps([['second.fits', 'first.fits'],
                                            ['.hidden.fits', 'second.fits']]))
            groups = [[root / name for name in group] for group in (
                ('second.fits', 'first.fits'), ('.hidden.fits', 'second.fits'),
            )]
            self.assertEqual(read_manifest(manifest), groups)
            manifest.write_text(json.dumps([['first.fits', 1]]))
            with self.assertRaisesRegex(ValueError, 'arrays of FITS paths'):
                read_manifest(manifest)

    def test_single_retained_allocation_with_one_open_per_fits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scratch = root / 'scratch'
            scratch.mkdir()
            values = np.arange(6 * 5 * 7).reshape(6, 5, 7).astype(np.int16)
            files = [root / f'{idx}.fits' for idx in range(len(values))]
            for path, frame in zip(files, values):
                fits.PrimaryHDU(frame).writeto(path)
            calls = []
            touched = []
            original_section = Section.__getitem__

            def read(section, key):
                if isinstance(key, tuple) and isinstance(key[0], slice):
                    calls.append((key[0].stop - key[0].start, key[1].stop - key[1].start))
                return original_section(section, key)

            def open_frame(*args, **kwargs):
                touched.extend(list(path.name for path in scratch.glob('*/*')))
                return original_open(*args, **kwargs)

            original_open = fits.open
            roi = (1, 5, 2, 6)
            expected = reference(values[:, 1:5, 2:6], (2,))
            disk_bytes = expected.size * expected.itemsize + 4096
            with (patch('rtn.data.fits.open', side_effect=open_frame) as opened,
                  patch.object(Section, '__getitem__', read),
                  patch('rtn.data.disk_usage', return_value=SimpleNamespace(free=disk_bytes))):
                with prepare_stack([files[:2], files[2:]], 'c4', roi, band_rows=3,
                                   working_bytes=128, scratch=scratch) as result:
                    self.assertEqual(opened.call_count, len(files))
                    self.assertEqual(calls, [(1, 4)] * (len(files) * 4))
                    self.assertEqual(set(touched), {'traces.npy'})
                    np.testing.assert_array_equal(result.images, expected)
                    np.testing.assert_array_equal(result.rms, expected.std(axis=0))
                    self.assertFalse(result.traces.flags.writeable)
                self.assertEqual(list(scratch.iterdir()), [])
                with self.assertRaisesRegex(ValueError, 'group 1, frame 2'):
                    prepare_stack([[files[0], root / 'missing.fits']], 'c4', roi, scratch=scratch)
                self.assertEqual(list(scratch.iterdir()), [])

    def test_retained_scratch_reservation_validates_quota_before_reading(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            group = [root / 'first.fits', root / 'second.fits']
            with (patch('rtn.data.os.posix_fallocate', create=True,
                        side_effect=OSError(errno.ENOSPC, 'full')) as reserve,
                  patch('rtn.data.fits.open') as fits_open):
                with self.assertRaises(OSError) as exc:
                    prepare_stack([group], 'c4', (0, 1, 0, 1), scratch=root)
            reserve.assert_called_once()
            fits_open.assert_not_called()
            self.assertEqual(exc.exception.errno, errno.ENOSPC)
            self.assertEqual(list(root.iterdir()), [])

    def test_frame_stripes_keep_order_across_groups_and_final_partial_stripe(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(42)
            values = rng.integers(10, 30_000, size=(7, 2, 4), dtype=np.int16)
            paths = [root / f'{index}.fits' for index in range(len(values))]
            for path, frame in zip(paths, values):
                fits.PrimaryHDU(frame).writeto(path)
            # Three frames per stripe, crossing the group boundary, then a short final stripe.
            expected = reference(values, (2,))
            with patch('rtn.data.os.posix_fallocate', create=True,
                       side_effect=OSError(errno.EOPNOTSUPP, 'unsupported')) as reserve:
                with prepare_stack([paths[:2], paths[2:]], 'c4', (0, 2, 0, 4), scratch=root,
                                   band_rows=1, working_bytes=2 * 3 * values[0].size * 8) as stack:
                    np.testing.assert_array_equal(stack.images, expected)
                    np.testing.assert_array_equal(stack.rms, expected.std(axis=0))
            reserve.assert_called_once()

    def test_c4_active_origins_and_bounds(self):
        # The default C4 patch is relative to the overscan-trimmed image.
        cases = {
            (1152, 1152): (0, 752, 400, 1152),
            (1509, 2252): (35, 1509, 50, 2152),
            (754, 1126): (18, 754, 25, 1076),
            (1031, 1551): (4, 1027, 10, 1541),
            (515, 775): (2, 513, 5, 770),
            (4096, 4160): (0, 4096, 0, 4096),
        }
        plan = plan_groups([['first', 'second']], 'c4')
        for shape, (y0, y1, x0, x1) in cases.items():
            hdu = SimpleNamespace(shape=shape, header={})
            with self.subTest(shape=shape):
                self.assertEqual(_stored_window(hdu, 'c4', None, plan.roi)[0],
                                 (y0, y0 + 256, x0, x0 + 256))
                full_roi = (0, y1 - y0, 0, x1 - x0)
                self.assertEqual(_stored_window(hdu, 'c4', None, full_roi)[0],
                                 (y0, y1, x0, x1))

    def test_c4_gain_planes_and_translated_crop(self):
        raw = SimpleNamespace(shape=(8192, 4160), header={})
        for requested, offset in ((None, 0), ('high', 0), ('low', 4096)):
            self.assertEqual(_stored_window(raw, 'c4', requested, (1, 3, 5, 8))[0],
                             (1 + offset, 3 + offset, 5, 8))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            files = [root / f'{idx}.fits' for idx in range(3)]
            upper = []
            lower = []
            for index, file in enumerate(files):
                pixels = np.arange(6 * 8, dtype=np.uint16).reshape(6, 8) * (index + 1)
                hdu = fits.PrimaryHDU(pixels)
                hdu.header.update(QUADRANT=1, QXSTART=5, QXEND=12, QYSTART=2, QYEND=4,
                                  ORIGNAX1=4160, ORIGNAX2=8192, NQPLANE=2, QHIOUTY1=1,
                                  QHIOUTY2=3, QLOOUTY1=4, QLOOUTY2=6, LQYSTART=4098, LQYEND=4100)
                hdu.writeto(file)
                upper.append(pixels[:2, 1:4])
                lower.append(pixels[3:5, 1:4])
            for plane, source in ((None, upper), ('high', upper), ('low', lower)):
                with prepare_stack([files], 'c4', (1, 3, 5, 8), plane=plane, scratch=root) as stack:
                    np.testing.assert_array_equal(stack.images, reference(source))
                    self.assertEqual(stack.origin, (1, 5))

    def test_c5_hdu_and_mixed_physical_encodings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            arrays = np.arange(4 * 6 * 7, dtype=np.int16).reshape(4, 6, 7)
            expected = arrays.astype(np.float64) + 35_000
            expected[2] += 0.25
            files = [root / f'{idx}.fits' for idx in range(len(arrays))]
            for index, (file, values) in enumerate(zip(files, expected)):
                primary = fits.PrimaryHDU(np.zeros((6, 7)))
                if index == 2:
                    # An ordinary scaled image in a physical C5 crop.
                    values = values[1:5, 2:6]
                    image = fits.ImageHDU(((values - 35000) * 4).astype(np.int16))
                    image.header.update(BSCALE=0.25, BZERO=35000, QUADRANT=1, QXSTART=3,
                                        QXEND=6, QYSTART=2, QYEND=5, ORIGNAX1=7, ORIGNAX2=6)
                elif index == 3:
                    image = fits.CompImageHDU(values.astype(np.uint16), tile_shape=(1, 7))
                else:
                    image = fits.ImageHDU(values.astype(np.uint16))
                fits.HDUList([primary, image]).writeto(file)
            expected = reference(expected[:, 1:5, 2:6])
            plan = plan_groups([files], 'c5', (1, 5, 2, 6), working_bytes=256)
            with prepare_stack([files], 'c5', plan.roi, scratch=root) as result:
                np.testing.assert_array_equal(result.images, expected)
            output = np.empty((1, 4, 4))
            traces, rms = load_centered_band(plan, slice(1, 2), out=output)
            self.assertIs(traces, output)
            np.testing.assert_array_equal(traces.transpose(2, 0, 1), expected[:, 1:2])
            np.testing.assert_array_equal(rms, expected[:, 1:2].std(axis=0))
            invalid = root / 'no-hdu1.fits'
            fits.PrimaryHDU(np.zeros((6, 7))).writeto(invalid)
            with self.assertRaisesRegex(ValueError, 'image in HDU 1'):
                prepare_stack([[invalid, files[0]]], 'c5', plan.roi, scratch=root)

    def test_compressed_geometry_header_matches_public_metadata_and_pixels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.arange(6 * 8, dtype=np.uint16).reshape(6, 8) + 32_000
            cards = {'QUADRANT': 1, 'QXSTART': 45, 'QXEND': 52, 'QYSTART': 1,
                     'QYEND': 6, 'ORIGNAX1': 11_752, 'ORIGNAX2': 8_750}
            for compression in ('RICE_1', 'GZIP_1'):
                for cropped in (False, True):
                    with self.subTest(compression=compression, cropped=cropped):
                        file = root / 'fixture.fits'
                        image = fits.CompImageHDU(pixels, compression_type=compression, tile_shape=(1, 8))
                        if cropped:
                            image.header.update(cards)
                        fits.HDUList([fits.PrimaryHDU(), image]).writeto(file, overwrite=True)
                        start = 45 if cropped else 1
                        roi = (1, 4, start, start + 5)
                        with fits.open(file, memmap=False) as hdus:
                            hdu = hdus[1]
                            window, source = _stored_window(hdu, 'c5', None, roi)
                            public = hdu.header
                            chosen = _geometry_header(hdu)
                            for key in cards:
                                self.assertEqual(chosen.get(key), public.get(key))
                            if compression == 'GZIP_1':
                                self.assertIs(chosen, public)
                            with patch('rtn.data._LEGACY_RICE_HEADERS', False):
                                self.assertIs(_geometry_header(hdu), public)
                                self.assertEqual(_stored_window(hdu, 'c5', None, roi), (window, source))
                            y0, y1, x0, x1 = window
                            np.testing.assert_array_equal(hdu.section[y0:y1, x0:x1], pixels[1:4, 1:6])

    def test_singleton_blocks_keep_frame_major_reductions(self):
        rng = np.random.default_rng(744)
        for width in (1, 3):
            shape = (600, 1, width)
            values = rng.normal(size=shape) * rng.choice((1e-8, 1.0, 1e5), size=shape)
            expected = reference(values, (257,))
            plan = plan_groups([range(257), range(343)], 'c4', (0, 1, 0, width),
                               working_bytes=32 * 600 * 2)
            centered = np.ascontiguousarray(values.transpose(1, 2, 0))
            rms = _center_traces(plan, centered)
            np.testing.assert_array_equal(centered.transpose(2, 0, 1), expected)
            np.testing.assert_array_equal(rms, expected.std(axis=0))
