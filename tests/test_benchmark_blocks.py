"""Small fixtures for the scheduled block benchmark."""

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_screening
from scripts.benchmark_blocks import check_input, gpu_summary
from scripts.benchmark_screening import compare_arrays, ordered_paths
from scripts.compare_block_labels import decisions
from scripts.compare_fel_blocks import resources
from scripts.report_block_benchmark import collect, read, render
from rtn.processing import LEDGER, uuid7


class BenchmarkTests(unittest.TestCase):
    def test_retention_checks_destination_and_revision_before_reading_frames(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            config = benchmark_screening.Config(None, dict(SCHEDULER="pbs", RESULTS_ROOT=str(root / "results"),
                                                          C4_FITS=str(root), REFERENCE=str(root)))
            args = ["--cameras", "c4", "--retain-paper"]
            env = dict(PBS_JOBID="1", PBS_NCPUS="1", RTN_JOB_ID=uuid7(), RTN_EXPERIMENT_ID=uuid7(),
                       RTN_SUBMITTED_COMMIT="a" * 40)
            with (patch.dict("os.environ", env, clear=True), patch("sys.stderr", new_callable=io.StringIO),
                  patch.object(benchmark_screening.Config, "load", return_value=config),
                  patch("rtn.tracking.revision", return_value=dict(commit="b" * 40, source_dirty=False)),
                  patch.object(benchmark_screening, "benchmark") as benchmark):
                with self.assertRaisesRegex(ValueError, "RESULTS_ROOT"):
                    benchmark_screening.main(["../elsewhere", *args])
                with self.assertRaisesRegex(RuntimeError, "checkout"):
                    benchmark_screening.main(["study", *args])
                benchmark.assert_not_called()

    def test_existing_report_reproduces_and_linked_copy_has_all_ids(self):
        source = LEDGER.parent / "modular/fel-blocks-20261214"
        self.assertEqual(render(collect(source)), (source / "report.html").read_text())
        rows = collect(source, historical_ids=True)
        self.assertEqual(len({r["run_id"] for r in rows}), 12)
        report = render(rows)
        for row in rows:
            for key in ("run_id", "job_id", "experiment_id"):
                self.assertIn(row[key], report)

    def test_root_samples_stay_separate_from_tree_peaks_in_comparison_and_report(self):
        samples = dict(process_tree_peak_pss_bytes=None, process_tree_sample_count=0,
                       root_process_sample_count=2, root_process_sample_interval_seconds=1,
                       root_process_peak_pss_bytes=9 << 20, root_process_peak_rss_bytes=12 << 20,
                       root_process_mean_pss_bytes=8 << 20, root_process_pss_sampled_seconds=2,
                       root_process_peak_processes=1, root_process_peak_threads=3)
        measured = resources({"resources": dict(samples, cuda_allocator=None, stages={"fit_g1": samples})})
        self.assertEqual(measured["stages"]["fit_g1"], samples)
        self.assertEqual({key: measured[key] for key in samples}, samples)

        def partial(path):
            data = read(path)
            if path.name == "comparison.json":
                runs = data["cameras"]["c4"]["runs"]
                for phase in ("initial", "refined"):
                    runs["cpu"][phase]["resources"] = measured
                runs["trf"]["initial"]["resources"] = measured
                runs["trf"]["refined"]["resources"] = {"process_tree_peak_pss_bytes": 4 << 20}
            return data

        with patch("scripts.report_block_benchmark.read", side_effect=partial):
            rows = collect(LEDGER.parent / "modular/fel-blocks-20261214")
        self.assertIsNone(rows[0]["peak_pss_mib"])
        self.assertEqual((rows[0]["root_peak_pss_mib"], rows[0]["root_peak_rss_mib"]), (9, 12))
        self.assertEqual((rows[1]["peak_pss_mib"], rows[1]["root_peak_pss_mib"]), (4, 9))
        html = render(rows)
        self.assertIn("Tree PSS (MiB)", html)
        self.assertIn("Root RSS (MiB)", html)
        self.assertIn("<td>—</td><td>9</td><td>12</td>", html)
        self.assertIn("unavailable measurement", html)

    def test_roundoff_never_excuses_changed_masks_histograms_or_large_score_errors(self):
        with TemporaryDirectory() as work:
            new, old = (Path(work) / name for name in ("new", "old"))
            for dest in (new, old):
                dest.mkdir()
                for name in ("hist.npz", "all_hist.npz"):
                    np.savez(dest / name, counts=[1, 2, 3])
                np.savez(dest / "screen.npz", ad=[1.0], candidate_mask=[False])
            np.savez(new / "screen.npz", ad=[1.0 + 2e-13], candidate_mask=[False])
            report = compare_arrays(new, old, 999)
            self.assertEqual(report["screen.npz"]["differences"]["ad"]["n"], 1)
            for score, mask in ((1.0, True), (1.001, False)):
                np.savez(new / "screen.npz", ad=[score], candidate_mask=[mask])
                with self.assertRaises(ValueError):
                    compare_arrays(new, old, 999)
            np.savez(new / "screen.npz", ad=[1.0], candidate_mask=[False])
            np.savez(new / "hist.npz", counts=[0, 3, 3])
            with self.assertRaises(ValueError):
                compare_arrays(new, old, 999)

    def test_cross_site_family_and_binary_decisions(self):
        change = decisions(np.array([1, 3, 5]), np.array([3, 5, 5]))
        self.assertEqual(change, {"pixels": 3, "changed_family": 2, "changed_binary": 1})
        with self.assertRaises(ValueError):
            decisions(np.array([1, 0]), np.array([1, 3]))

    def test_require_exact_roi_and_prepared_data(self):
        with TemporaryDirectory() as work:
            folder = Path(work) / "prepared/c4"
            folder.mkdir(parents=True)
            data = dict(sensor="c4", shape=[999, 256, 256], origin=[0, 0],
                        candidate_count=14432, artifact_sha256={})
            for name in ("hist.npz", "screen.npz", "all_hist.npz"):
                (folder / name).write_bytes(b"fixture")
                data["artifact_sha256"][name] = hashlib.sha256(b"fixture").hexdigest()
            metadata = folder / "metadata.json"
            metadata.write_text(json.dumps(data))
            self.assertEqual(check_input(Path(work), "c4"), folder)
            (folder / "all_hist.npz").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "archive"):
                check_input(Path(work), "c4")
            metadata.write_text(json.dumps(dict(data, origin=[1, 0])))
            with self.assertRaisesRegex(ValueError, "block"):
                check_input(Path(work), "c4")

    def test_files_follow_original_order_and_cannot_escape_directory(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            manifest = folder / "frames.jsonl"
            for names in (["b.fits", "a.fits"], ["a.fits", "a.fits"], ["../other.fits", "a.fits"]):
                manifest.write_text("\n".join(json.dumps(dict(index=i, name=n)) for i, n in enumerate(names)))
                if names[0] == "b.fits":
                    self.assertEqual(ordered_paths(manifest, folder, 2), [folder / n for n in names])
                else:
                    with self.assertRaises(ValueError):
                        ordered_paths(manifest, folder, 2)

    def test_only_one_gpu_model_and_valid_samples(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "gpu.csv"
            path.write_text("GPU, 560, 0, 2, 100, 8000, 40\nGPU, 560, 80, 14, 400, 8000, 100\n")
            result = gpu_summary(path)
            self.assertEqual(result["mean_pct"], 40)
            self.assertEqual(result["peak_memory_mib"], 400)
            for value in ("", "GPU, 560, 110, 0, 0, 8000, 50\n", path.read_text().replace("GPU", "other", 1)):
                path.write_text(value)
                with self.assertRaises(ValueError):
                    gpu_summary(path)
