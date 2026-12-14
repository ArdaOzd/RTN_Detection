"""Verify RTN plots against the stored measurements and model definitions."""

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from codes.modular.common_fit import predict
from codes.modular.compare_data import pack_histograms, save_json, save_npz
from codes.modular.visualization import RTNVisualizer
from rtn.models import gaussian_3


class VisualizationTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_first_block_trace_and_frame_follow_the_saved_time_axis(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "example_1q1b.npy"
            data = np.zeros((256, 256, 4), dtype="<u2")
            data[21, 33] = [3, 5, 1, 6]
            np.save(path, data)
            view = RTNVisualizer()
            np.testing.assert_array_equal(view.plot_image(path, frame=3).images[0].get_array(), data[:, :, 3])
            trace = view.plot_trace(path, pixel=(21, 33)).lines[0].get_ydata()
            np.testing.assert_array_equal(trace, data[21, 33])
            histogram = view.plot_histogram(path, pixel=(21, 33))
            self.assertEqual(histogram.patches[0].get_data().values.sum(), 4)

    def test_import_and_construction_do_not_initialize_plotting(self):
        subprocess.run(
            [sys.executable, "-c", (
                "import sys; from codes.modular.visualization import RTNVisualizer; RTNVisualizer(); "
                "assert not {'numpy', 'matplotlib', 'astropy'}.intersection(sys.modules)"
            )],
            check=True,
        )

    def test_image_origin_and_pixel_trace_from_npy(self):
        stack = np.arange(24).reshape(3, 2, 4)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "raw.npy"
            np.save(path, stack)
            save_json(path.with_name("tile.json"), {"active_origin_yx": [10, 20]})
            visualizer = RTNVisualizer()
            image = visualizer.plot_image(path, frame=2).images[0]
            np.testing.assert_array_equal(image.get_array(), stack[2])
            self.assertEqual(tuple(image.get_extent()), (19.5, 23.5, 11.5, 9.5))
            trace = visualizer.plot_trace(path, pixel=(11, 22)).lines[0]
            np.testing.assert_array_equal(trace.get_ydata(), stack[:, 1, 2])
            histogram = visualizer.plot_histogram(path, pixel=(11, 22), coordinates="sensor")
            self.assertEqual(histogram.patches[0].get_data().values.sum(), 3)

    def test_fits_image_reads_the_physical_roi(self):
        image = np.arange(30, dtype=np.uint16).reshape(5, 6)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "image.fits"
            fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(image)]).writeto(path)
            result = RTNVisualizer().plot_image(path, camera="c5", roi=(2, 5, 1, 5)).images[0]
            np.testing.assert_array_equal(result.get_array(), image[2:5, 1:5])
            self.assertEqual(tuple(result.get_extent()), (.5, 4.5, 4.5, 1.5))

    def test_prepared_histograms_and_subset_fit_use_saved_pixel_and_frame_split(self):
        with tempfile.TemporaryDirectory() as work:
            prepared = Path(work) / "prepared"
            prepared.mkdir()
            run = Path(work) / "run"
            run.mkdir()
            coords = np.array([[0, 0], [1, 2]])
            origin = [10, 20]
            screen = dict(coords=coords, sensor_coords=coords + origin, ad=np.arange(6).reshape(2, 3),
                          candidate_mask=np.array([[True, False, False], [False, False, True]]))
            save_npz(prepared / "screen.npz", screen)
            save_json(prepared / "metadata.json", {"origin": origin})
            all_hist = pack_histograms(range(6), [[1], [2, 3], [3], [4], [5], [2, 4, 8]])
            save_npz(prepared / "all_hist.npz", all_hist)
            hist = pack_histograms([0, 5], [[1], [2, 4, 8]])
            hist.update(train_counts=np.array([1, 1, 3, 5]), test_counts=np.array([0, 1, 1, 3]))
            save_npz(prepared / "hist.npz", hist)
            params = np.array([.2, .3, 6., 1., 2.])
            fit_archive = dict(coords=coords[1:], sensor_coords=coords[1:] + origin, candidate_index=[1],
                               final_class=[3], g3_params=[params])
            save_npz(run / "fits.npz", fit_archive)
            save_json(run / "metadata.json", {"fit_split": "train", "prepared_metadata_sha256":
                      hashlib.sha256((prepared / "metadata.json").read_bytes()).hexdigest()})
            visualizer = RTNVisualizer()
            screen_ax = visualizer.plot_screen(prepared, coordinates="sensor")
            self.assertEqual(tuple(screen_ax.images[0].get_extent()), (19.5, 22.5, 11.5, 9.5))
            ax = visualizer.plot_histogram(prepared, pixel=(0, 1))
            np.testing.assert_array_equal(ax.patches[0].get_data().values, [2, 3])
            ax = visualizer.plot_fit(prepared, run, pixel=(11, 22), coordinates="sensor")
            counts, edges, _ = ax.patches[0].get_data()
            np.testing.assert_array_equal(counts, [1, 3, 5])
            np.testing.assert_array_equal(edges, [4.5, 5.5, 6.5, 7.5])
            model, *components = ax.lines
            np.testing.assert_allclose(model.get_ydata(), 9 * predict(model.get_xdata(), params, 3))
            np.testing.assert_allclose(sum(line.get_ydata() for line in components), model.get_ydata())
            output = Path(work) / "fit.png"
            ax.figure.savefig(output)
            self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(output.stat().st_size, 5000)
            with self.assertRaisesRegex(ValueError, "candidate index"):
                visualizer.plot_fit(hist, dict(fit_archive, candidate_index=[0]), screen=screen)

    def test_binned_numpy_input_uses_bin_width_for_counts(self):
        params = np.array([4., 1.])
        counts, edges = np.histogram([1, 2, 2, 3, 5, 6], bins=[0, 2, 4, 6])
        view = RTNVisualizer()
        ax = view.plot_binned(counts, edges, family=1, params=params)
        curve = ax.lines[0]
        expected = 12 * predict(curve.get_xdata(), params, 1)
        np.testing.assert_allclose(curve.get_ydata(), expected)
        with self.assertRaisesRegex(ValueError, "unequal bins"):
            view.plot_binned(counts, [0, 1, 2, 4], family=1, params=params)

    def test_legacy_record_uses_the_same_curve_and_histogram_density(self):
        values = np.array([1, 1, 2, 2, 4, 5])
        params = [.2, .25, 3., 1., 2.]
        record = {"best_model": "3g", "alternatives": {"3g": {"parameters": params}}}
        ax = RTNVisualizer(normalization="density").plot_fit(values, record)
        curve = ax.lines[0]
        np.testing.assert_allclose(curve.get_ydata(), gaussian_3(curve.get_xdata(), *params, dx=1.))
        density, edges, _ = ax.patches[0].get_data()
        self.assertAlmostEqual(np.dot(density, np.diff(edges)), 1.0)


if __name__ == "__main__":
    unittest.main()
