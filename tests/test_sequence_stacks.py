"""Exercise FEL-style frame discovery and lossless stack exports."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from codes.modular.images import ImageReader
from rtn.processing import uuid7
from scripts.sequence_stacks import discover, run, write_stack
from scripts.verify_sequence_stacks import verify_collection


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
    def test_collection_readback_matches_receipt_and_detects_modified_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("left_1q", "right_1q"):
                directory = root / name
                directory.mkdir()
                for n in range(3):
                    write_frame(directory / f"{n}.fits", n, compressed=True)
            receipt = root / "receipt"
            receipt.mkdir()
            record = dict(experiment_id=uuid7(), job_id=uuid7(), run_id=uuid7(), commit="a" * 40)
            run([("c4", root)], 1, receipt, record)
            with patch("astropy.io.fits.open", side_effect=AssertionError):
                counts = verify_collection(receipt)
            self.assertEqual((counts["c4"]["blocks"], counts["c4"]["frames"]), (2, 6))
            stack = np.load(root / "right_1q1b.npy", mmap_mode="r+")
            stack[0, 0, 1] = 15
            stack.flush()
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_collection(receipt)

    def test_cubic_stack_uses_name_instead_of_guessing_the_frame_axis(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sequence_1q1b.npy"
            data = np.lib.format.open_memmap(path, mode="w+", dtype="<u2", shape=(256, 256, 256))
            data[1, 5, 7] = 411
            data[7, 1, 5] = 901
            del data
            stack = ImageReader().read_npy(path)
            self.assertEqual(stack.images[7, 1, 5], 411)
            self.assertEqual(ImageReader(npy_layout="frames-first").read_npy(path).images[7, 1, 5], 901)
            ordinary = path.rename(path.with_name("ordinary.npy"))
            self.assertEqual(ImageReader().read_npy(ordinary).images[7, 1, 5], 901)

    def test_rejects_malformed_first_blocks(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sequence_1q1b.npy"
            for shape, dtype in [((256, 256, 1), "<u2"), ((256, 255, 2), "<u2"), ((256, 256, 2), "<f4")]:
                with self.subTest(shape=shape, dtype=dtype):
                    np.save(path, np.zeros(shape, dtype=dtype))
                    with self.assertRaises(ValueError):
                        ImageReader().read_npy(path)

    def test_multiple_batches_write_once_and_read_back_in_frame_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            series = Path(temporary) / "acquisition_1q"
            series.mkdir()
            inputs = tuple(series / f"{n:04}.fits" for n in range(129))

            def frame(path):
                return np.full((256, 256), int(path.stem), dtype=np.uint16)

            with patch("scripts.sequence_stacks._read", side_effect=frame), \
                    patch("scripts.sequence_stacks.np.save", wraps=np.save) as save:
                write_stack(series, inputs)
                save.assert_called_once()
            block = np.load(series.parent / "acquisition_1q1b.npy", mmap_mode="r")
            self.assertTrue(block.flags.c_contiguous)
            np.testing.assert_array_equal(block[0, 255, :], np.arange(len(inputs)))
            self.assertFalse(list(series.parent.glob(".rtn-*.tmp")))

    def test_bad_frame_never_publishes_a_partial_array(self):
        with tempfile.TemporaryDirectory() as temporary:
            series = Path(temporary) / "broken_1q"
            series.mkdir()
            files = [series / name for name in ("a.fits", "b.fits")]
            write_frame(files[0], 1, compressed=True)
            fits.PrimaryHDU(np.zeros((12, 12), dtype=np.uint16)).writeto(files[1])
            with self.assertRaises(ValueError):
                write_stack(series, files)
            self.assertFalse((series.parent / "broken_1q1b.npy").exists())
            self.assertFalse(list(series.parent.glob(".rtn-*.tmp")))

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
                    with patch("astropy.io.fits.open", side_effect=AssertionError):
                        mapped = ImageReader().read_npy(output)
                        images = mapped.images
                    self.assertEqual(mapped.origin, (0, 0))
                    self.assertIsInstance(images, np.memmap)
                    self.assertFalse(images.flags.writeable)
                    self.assertTrue(np.shares_memory(images, images.reshape(len(files), -1).T))
                    np.testing.assert_array_equal(images, expected[series].transpose(2, 0, 1))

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
