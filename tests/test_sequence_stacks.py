"""Exercise FEL-style frame discovery and lossless stack exports."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from scripts.sequence_stacks import discover, write_stack


def write_frame(path, offset, *, compressed):
    pixels = (np.arange(258 * 260).reshape(258, 260) * 137 + offset).astype(np.uint16)
    pixels[0, :4] = [0, 32767, 32768, 65535]
    if compressed:
        image = fits.CompImageHDU(pixels, compression_type="RICE_1")
        fits.HDUList([fits.PrimaryHDU(), image]).writeto(path)
    else:
        fits.PrimaryHDU(pixels).writeto(path)
    return pixels[:256, :256]


class SequenceStackTests(unittest.TestCase):
    def test_discovers_and_stacks_both_fel_frame_formats(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = {}
            source_names = ("frame2.fit", "Frame3.fits", "frame10.fits")
            ordered_names = ("Frame3.fits", "frame10.fits", "frame2.fit")
            for camera_index, (camera, compressed) in enumerate((("C4", False), ("C5", True))):
                series = root / camera / "sequence.001_1q"
                series.mkdir(parents=True)
                frames = {
                    name: write_frame(series / name, camera_index * 100 + index, compressed=compressed)
                    for index, name in enumerate(source_names)
                }
                expected[series] = np.stack([frames[name] for name in ordered_names], axis=-1)

                for name in ("average.fit", "average-2.fits"):
                    fits.PrimaryHDU(np.zeros((258, 260), dtype=np.float64)).writeto(series.parent / name)
                singleton = series.parent / "singleton"
                singleton.mkdir()
                write_frame(singleton / "frame.fits", 0, compressed=compressed)

            found = dict(discover(root))
            self.assertEqual(found.keys(), expected.keys())
            for series, files in found.items():
                with self.subTest(camera=series.parent.name):
                    self.assertEqual(files, tuple(series / name for name in ordered_names))
                    result = write_stack(series, files)
                    self.assertEqual(result["frames"], 3)
                    self.assertTrue(result["created"])

                    output = series.parent / "sequence.001_1q1b.npy"
                    self.assertEqual(result["sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
                    stack = np.load(output)
                    self.assertEqual(stack.shape, (256, 256, 3))
                    self.assertEqual(stack.dtype, np.dtype("uint16"))
                    np.testing.assert_array_equal(stack, expected[series])

    def test_reuses_matching_stack_and_preserves_a_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            series = Path(temporary) / "sequence.001_1q"
            series.mkdir()
            files = (series / "a.fits", series / "b.fits")
            for index, path in enumerate(files):
                write_frame(path, index, compressed=True)

            original = write_stack(series, files)
            output = series.parent / "sequence.001_1q1b.npy"
            modified_at = output.stat().st_mtime_ns
            reused = write_stack(series, files)
            self.assertFalse(reused["created"])
            self.assertEqual(reused["sha256"], original["sha256"])
            self.assertEqual(output.stat().st_mtime_ns, modified_at)

            conflicting = np.load(output)
            conflicting[0, 0, 0] = 123
            np.save(output, conflicting)
            before = output.read_bytes()
            with self.assertRaises(ValueError):
                write_stack(series, files)
            self.assertEqual(output.read_bytes(), before)
