"""Small tests of the allocation guard, packing and overlapped host diagnostics."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from codes.modular import cluster, compare, solver_study
from codes.modular.common_fit import build_case
from codes.modular.cpu_fit import fit_cpu
from codes.modular.verify_results import read_arrays


class SolverStudyTests(unittest.TestCase):
    def test_slurm_grant_affinity_and_quota(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                solver_study.allocation()
        with (patch.dict(os.environ, {"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "12", "SLURM_NTASKS": "1"}),
              patch.object(os, "sched_getaffinity", return_value=range(8), create=True),
              patch.object(cluster, "_quota_limits", return_value=[6])):
            self.assertEqual(solver_study.allocation(), 6)

    def test_width_groups(self):
        lengths = np.array([14, 8, 10, 12, 15, 11, 12, 12, 25])
        groups = list(solver_study.batches(lengths, 3, adaptive=True))
        np.testing.assert_array_equal(np.concatenate(groups), np.argsort(lengths, kind="stable"))
        for rows in groups:
            self.assertLessEqual(len(rows), 3)
            self.assertLessEqual(lengths[rows].max(), 1.2 * lengths[rows].min())
        self.assertEqual(list(solver_study.batches(np.array([]), 3, adaptive=True)), [])
        with self.assertRaises(ValueError):
            list(solver_study.batches(lengths, 0, adaptive=True))

    def test_deferred_scores_match_reference(self):
        x = np.arange(-25., 26.)[None, :]
        mask = np.ones_like(x, bool)
        counts = np.rint(200 * np.exp(-0.5 * (x / 4) ** 2))
        test = np.rint(counts / 3)
        case = build_case(counts, x, mask, np.zeros(1), "c4", 3)
        result = fit_cpu(case)
        params = result["params"]
        details = {key: result[key] for key in ("status", "converged", "nfev", "start_index",
                                                 "total_nfev", "starts_attempted", "starts_converged")}
        scored = solver_study._diagnostics(case, test, *solver_study._defer(case, params, **details))
        old = compare.fit_chunk((counts, x, mask, test, np.zeros(1)), "cpu", "c4", 3, {}, "train")
        self.assertEqual(set(scored), set(old))
        for key in scored:
            np.testing.assert_array_equal(scored[key], old[key])

    def test_parallel_cpu_preserves_order_and_all_outputs(self):
        from codes.modular.compare_data import digest, save_json, save_npz
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, {"PBS_JOBID": "2", "PBS_NCPUS": "2"}):
            root = Path(work)
            lengths = np.array([18, 19, 16, 20, 17])
            coords = np.column_stack((np.zeros(len(lengths), dtype=int), np.arange(len(lengths))))
            save_npz(root / "screen.npz", dict(coords=coords, sensor_coords=coords, split=np.zeros(len(coords)),
                                                centered_median=np.zeros((1, len(coords)))))
            counts = np.arange(lengths.sum()) % 7
            save_npz(root / "hist.npz", dict(offsets=np.r_[0, lengths.cumsum()], counts=counts,
                                              left_center=-lengths // 2))
            save_json(root / "metadata.json", {"sensor": "c4", "artifact_sha256": {
                key: digest(root / key) for key in ("hist.npz", "screen.npz")}})
            compare.fit(root, "cpu", 3, root / "old", batch_size=2)
            result = compare.fit(root, "cpu", 3, root / "new", execution=solver_study.ParallelFits(),
                                 workers=2, batch_size=2)
            self.assertEqual(result["execution"]["pool_size"], 2)
            self.assertEqual(result["execution"]["scheduler"], "pbs")
            single = compare.fit(root, "cpu", 3, root / "single", execution=solver_study.ParallelFits(),
                                 workers=1, batch_size=2)
            self.assertEqual(single["execution"]["pool_size"], 0)
            self.assertEqual(digest(root / "single/fits.npz"), digest(root / "new/fits.npz"))
            old, new = (read_arrays(root / name / "fits.npz") for name in ("old", "new"))
            self.assertEqual(set(old), set(new))
            for key, value in old.items():
                np.testing.assert_array_equal(value, new[key])


if __name__ == "__main__":
    unittest.main()
