"""A headless broad scan preserves the retained workflow's scientific output."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from astropy.io import fits

from rtn.data import plan_groups, prepare_stack
from rtn.fit import fit_candidates
from rtn.screen import candidate_coordinates, screen_traces
from rtn.stream import plan_storage, run_banded


def write_acquisitions(directory, camera):
    rng = np.random.default_rng(42)
    groups = []
    for group_id, length in enumerate((116, 121)):
        group = []
        states = rng.choice([-25, 0, 25], (length, 4, 5), p=(.18, .64, .18))
        noise = rng.normal(3_900 + group_id * 100, 4., states.shape)
        raw = np.rint(states + noise).astype(np.uint16)
        raw[:, 0, 0] = 4_000
        raw[-1, 2, 1] = 16_000
        for index, frame in enumerate(raw):
            path = directory / f'{group_id}-{index:03}.fits'
            if camera == 'c4':
                fits.PrimaryHDU(frame).writeto(path)
            else:
                hdu = fits.CompImageHDU(frame, compression_type='RICE_1', tile_shape=(1, 5))
                hdu.header.update(QUADRANT=1, QRTNVER=1, NQPLANE=1,
                                  QYSTART=1, QYEND=4, QXSTART=45, QXEND=49,
                                  ORIGNAX1=11752, ORIGNAX2=8750)
                fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
            group.append(path)
        # Reverse order to ensure the logic does not substitute lexical ordering.
        groups.append(tuple(reversed(group)))
    return tuple(groups)


def archive_content(path):
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read('metadata.json'))
        products = {name: archive.read(name) for name in archive.namelist() if name != 'metadata.json'}
    return metadata, products


class StreamTests(unittest.TestCase):
    def test_scratch_preflight(self):
        patch_roi = SimpleNamespace(shape=(256, 256, 10_000), band_rows=256)
        quarter = SimpleNamespace(shape=(4375, 5832, 10_000), band_rows=11)
        with patch('rtn.stream.disk_usage', return_value=SimpleNamespace(free=4 * 1024**4)):
            self.assertEqual(plan_storage(patch_roi).mode, 'retained')
            stream = plan_storage(quarter)
            self.assertEqual(stream.mode, 'banded')
            self.assertLessEqual(stream.scratch_bytes, 16 * 1024**3)
            self.assertGreater(stream.first_pass_band_reads, 1)
            with self.assertRaisesRegex(OSError, 'Retaining'):
                plan_storage(quarter, mode='retained')
            with self.assertRaisesRegex(OSError, 'One FITS row'):
                plan_storage(quarter, max_scratch=400 * 1024**2)
        with patch('rtn.stream.disk_usage', return_value=SimpleNamespace(free=64 * 1024**2)):
            self.assertEqual(plan_storage(patch_roi).mode, 'banded')

    def test_real_c4_retained_and_banded_archives_agree_with_global_cap(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            groups = write_acquisitions(folder, 'c4')
            manifest = folder / 'groups.json'
            manifest.write_text(json.dumps([[path.name for path in group] for group in groups]))
            command = [sys.executable, '-m', 'rtn', 'c4', '--manifest', str(manifest),
                       '--roi', '0', '4', '0', '5', '--seed', '171', '--max-threads', '1',
                       '--scratch', str(folder), '--band-rows', '1', '--candidate-limit', '12']
            outputs = [folder / f'{mode}.zip' for mode in ('retained', 'banded')]
            for mode, output in zip(('retained', 'banded'), outputs):
                process = subprocess.run([*command, '--storage', mode, '--output', str(output)],
                                         check=True, capture_output=True, text=True)
                self.assertIn(f'{mode} storage', process.stdout)
            retained, expected = archive_content(outputs[0])
            banded, actual = archive_content(outputs[1])
            self.assertEqual(expected, actual)
            self.assertGreater(retained['eligible_candidates'], 12)
            self.assertEqual(len(actual['fits.jsonl'].splitlines()), 12)
            self.assertEqual(retained['input_band_reads'], 1)
            self.assertGreater(banded['input_band_reads'], 4)
            self.assertLessEqual(banded['input_band_reads'], 7)
            self.assertFalse(list(folder.glob('rtn-*/')))
            before = hashlib.sha256(outputs[1].read_bytes()).digest()
            repeat = subprocess.run([*command, '--storage', 'banded', '--output', str(outputs[1])],
                                    capture_output=True, text=True)
            self.assertNotEqual(repeat.returncode, 0)
            self.assertEqual(before, hashlib.sha256(outputs[1].read_bytes()).digest())

    def test_real_c5_uncapped_bands_use_one_fit_pass_and_global_review(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            groups = write_acquisitions(folder, 'c5')
            roi = (0, 4, 44, 49)
            plan = plan_groups(groups, 'c5', roi, band_rows=2)
            strategy = plan_storage(plan, mode='banded', scratch=folder, band_rows=2)
            seed = 43
            with prepare_stack(groups, 'c5', roi, scratch=folder, band_rows=2) as stack:
                expected_ad, critical = screen_traces(stack.traces, seed=seed, block_pixels=1)
                expected_rms = stack.rms.copy()
                coords = candidate_coordinates(expected_ad, critical[-1], cap=None)
                retained = fit_candidates(stack, coords, 'c5', max_threads=1)
            banded = run_banded(plan, strategy, 'c5', scratch=folder, seed=seed,
                                max_threads=3, candidate_cap=None, batch_size=3)
            np.testing.assert_array_equal(expected_ad, banded.statistics)
            np.testing.assert_array_equal(expected_rms, banded.rms)
            np.testing.assert_array_equal(critical, banded.critical)
            self.assertEqual(banded.band_reads, 2)
            self.assertEqual(retained[2], banded.fits[2])
            self.assertEqual(retained[4], banded.fits[4])
            expected_rounds = retained[3]
            actual_rounds = banded.fits[3]
            self.assertEqual(len(expected_rounds), len(actual_rounds))
            self.assertGreater(sum(len(changed) for _, changed in expected_rounds), 0)
            for (thresholds, changed), (actual_thresholds, actual_changed) in zip(expected_rounds, actual_rounds):
                self.assertEqual(changed, actual_changed)
                self.assertEqual(tuple(thresholds), tuple(actual_thresholds))
                for model, errors in thresholds.items():
                    np.testing.assert_array_equal(errors, actual_thresholds[model])
            for expected, actual in zip(retained[0], banded.fits[0], strict=True):
                for key in ('idx', 'best_model', 'shift', 'sse'):
                    self.assertEqual(expected[key], actual[key])
                for model in expected['sse']:
                    if model in expected:
                        for left, right in zip(expected[model][:5], actual[model][:5], strict=True):
                            np.testing.assert_array_equal(left, right)


if __name__ == '__main__':
    unittest.main()
