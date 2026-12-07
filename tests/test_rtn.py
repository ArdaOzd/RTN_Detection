"""Synthetic FITS and science parity checks for the CPU analysis path."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rtn.runtime import configure_native_environment, fit_worker_count

configure_native_environment()

import numpy as np
from astropy.io import fits
from scipy.stats import anderson

from rtn.data import prepare_stack
from rtn.fit import _legacy_histogram, fit_candidates
from rtn.plots import curve_percentiles
from rtn.models import gaussian_3
from rtn.screen import candidate_coordinates, screen_traces


def reference_clip(group):
    values = np.asarray(group, dtype=np.float64)
    center = np.median(values, axis=0)
    width = 10 * np.std(values, axis=0, ddof=1)
    return np.where((values < center - width) | (values > center + width), center, values) - center


class PipelineTests(unittest.TestCase):
    def test_scaled_primary_and_per_pixel_clip(self):
        n_frames = 123
        data = np.zeros((n_frames, 1, 2), dtype=np.int16)
        data[:, 0, 0] = np.arange(n_frames) % 3
        data[-1, 0, 0] = 45
        data[:, 0, 1] = (np.arange(n_frames) % 3 - 1) * 20
        data[-1, 0, 1] = 55
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, pixels in enumerate(data):
                path = Path(directory) / f'{index}.fits'
                image = fits.PrimaryHDU(pixels)
                image.header['BSCALE'] = 0.25
                image.header['BZERO'] = 120
                image.writeto(path)
                paths.append(path)
            with prepare_stack([paths], 'c4', (0, 1, 0, 2), scratch=directory,
                               working_bytes=4096) as result:
                expected = reference_clip(data * 0.25 + 120)
                np.testing.assert_array_equal(result.images, expected)
                np.testing.assert_array_equal(result.rms, expected.std(axis=0))
                self.assertEqual(result.images[-1, 0, 0], 0)
                self.assertNotEqual(result.images[-1, 0, 1], 0)
                self.assertFalse(result.traces.flags.writeable)

    def test_compressed_offset_and_group_boundaries(self):
        rng = np.random.default_rng(42)
        raw = rng.integers(25_000, 55_000, (9, 4, 6), dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, pixels in enumerate(raw):
                path = Path(directory) / f'{index}.fits'
                image = fits.CompImageHDU(pixels, compression_type='RICE_1', tile_shape=(1, 6))
                image.header.update(QUADRANT=1, QXSTART=45, QYSTART=1, QXEND=50, QYEND=4,
                                    ORIGNAX1=11752, ORIGNAX2=8750)
                fits.HDUList([fits.PrimaryHDU(), image]).writeto(path)
                paths.append(path)
            with prepare_stack([paths[:4], paths[4:]], 'c5', (1, 4, 45, 50), scratch=directory,
                               band_rows=1, working_bytes=288) as result:
                expected = np.concatenate([reference_clip(group[:, 1:4, 1:6]) for group in (raw[:4], raw[4:])])
                np.testing.assert_array_equal(result.images, expected)
                np.testing.assert_array_equal(result.rms, expected.std(axis=0))
                self.assertEqual(result.origin, (1, 45))
            with self.assertRaisesRegex(ValueError, 'outside'):
                prepare_stack([paths], 'c5', (0, 1, 43, 46), scratch=directory)
            with self.assertRaisesRegex(ValueError, 'at least two'):
                prepare_stack([paths[:1]], 'c5', (0, 1, 44, 46), scratch=directory)

    def test_ad_matches_scalar_and_does_not_change_traces(self):
        traces = np.random.default_rng(55).normal(size=(3, 5, 999)).round()
        traces[0, 0] = 0
        before = traces.copy()
        for block in (1, 4, 15):
            stats, critical = screen_traces(traces, seed=39, block_pixels=block)
            rng = np.random.default_rng(39)
            expected = []
            for samples in traces.reshape(15, -1):
                reference = anderson(samples + rng.uniform(-0.5, 0.5, len(samples)))
                np.testing.assert_array_equal(critical, reference.critical_values)
                expected.append(reference.statistic)
            np.testing.assert_array_equal(stats.ravel(), expected)
        np.testing.assert_array_equal(before, traces)
        np.testing.assert_array_equal(candidate_coordinates(np.array([[0, 1, 2]]), 1), [[0, 2]])

    def test_histogram_edges_and_plot_quantiles(self):
        for samples in [np.array([0., 1.]), np.ones(3),
                        np.array([-.5, np.nextafter(.0, -.5), .0, np.nextafter(.0, .5), 1.5, 2.4]),
                        np.array([0.24, 0.32])]:
            edges, counts = _legacy_histogram(samples)
            np.testing.assert_array_equal(counts, np.histogram(samples, bins=edges)[0])
        grid = np.linspace(-50, 50, 500)
        params = np.array([[.2, .15, .1, 10, 4], [.2, .1, -.4, 12, 4], [.1, .2, .2, 14, 4]])
        target = np.percentile([gaussian_3(grid, *param) for param in params], [2.5, 9.5, 88, 98], axis=0)
        np.testing.assert_array_equal(curve_percentiles('3g', grid, params, [2.5, 9.5, 88, 98]), target)

    def test_worker_limit_uses_grant_instead_of_mpi_slots(self):
        with tempfile.NamedTemporaryFile(mode='w+') as slots:
            slots.write('host\n')
            slots.flush()
            with patch.dict(os.environ, {'MAX_THREADS': '4', 'PBS_NODEFILE': slots.name, 'PBS_NCPUS': '3'}, clear=True):
                with (patch('rtn.runtime.os.cpu_count', return_value=8),
                      patch('rtn.runtime.os.sched_getaffinity', create=True, return_value=set(range(7))),
                      patch('rtn.runtime._quota_limits', return_value=iter(()))):
                    self.assertEqual(fit_worker_count(), 3)
                    self.assertEqual(fit_worker_count(1), 1)

    def test_global_downgrades_keep_pass_boundary_and_center_exemption(self):
        def result(model, index, dimension, mean_index, bad_ratio=False):
            params = np.ones(dimension)
            params[mean_index] = 0  # Zero mean would trigger the relative test without the exemption.
            if bad_ratio:
                params[0] = 0
            errors = np.full(dimension, 0.1)
            return {'best_model': model, 'idx': (0, index), 'errors': errors, model: (params,)}

        fitted = []
        for index in range(20):
            initial = result('5g', index, 8, 4, bad_ratio=index < 12)
            restricted = result('3g', index, 5, 2, bad_ratio=index < 11)
            one = result('1g', index, 3, 1)
            fitted.append((initial, {3: restricted, 1: one}))
        with patch('rtn.fit._fit_all', return_value=(fitted, {})):
            results, _, before, rounds, _, _ = fit_candidates(None, np.zeros((20, 2)), 'c5')
        self.assertEqual(dict(before), {'5g': 20})
        self.assertEqual([len(changes) for _, changes in rounds], [12, 11, 0])
        self.assertEqual([result['best_model'] for result in results], ['1g'] * 11 + ['3g'] + ['5g'] * 8)

    def test_order_and_results_across_process_batches(self):
        rng = np.random.default_rng(55)
        modes = rng.choice([-30, 0, 30], size=(3, 4, 350), p=(.2, .6, .2))
        data = (modes + rng.normal(0, 4.5, modes.shape)).round()
        data[0, 0] = 0
        coords = np.argwhere(np.ones(data.shape[:2]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'traces.npy'
            np.save(path, data)
            from types import SimpleNamespace
            stack = SimpleNamespace(filename=path, traces=np.load(path, mmap_mode='r'))
            for camera in ('c4', 'c5'):
                serial = fit_candidates(stack, coords, camera, max_threads=1, batch_size=3)
                parallel = fit_candidates(stack, coords, camera, max_threads=2, batch_size=2)
                self.assertEqual(serial[2], parallel[2])
                self.assertEqual(serial[4], parallel[4])
                self.assertEqual(serial[0][0]['best_model'], 'failed')
                self.assertEqual([round_[1] for round_ in serial[3]], [round_[1] for round_ in parallel[3]])
                for one, many in zip(serial[0], parallel[0]):
                    for key in ('idx', 'best_model', 'shift', 'sse'):
                        self.assertEqual(one[key], many[key])
                    for family in one['sse']:
                        if family in one:
                            np.testing.assert_array_equal(one[family][0], many[family][0])
                            np.testing.assert_array_equal(one[family][1], many[family][1])


if __name__ == '__main__':
    unittest.main()
