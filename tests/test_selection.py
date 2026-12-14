"""Verify configurable second-round selection through the refinement entry point."""

import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

import numpy as np

from codes.modular.common_fit import predict
from codes.modular.compare import fit
from codes.modular.compare_data import digest, pack_histograms, read_json, save_json, save_npz
from codes.modular.refine import refine
from codes.modular.science import _read_archive
from codes.modular.selection import NestedSelector, RefitSelection, ResidualSelector
from codes.modular.selector_math import projected_sse


FROZEN_POLICY = Path(__file__).resolve().parents[1] / "codes" / "modular" / "refinement_policy_v2.json"


@dataclass(frozen=True)
class ColumnSelector:
    column: int

    name: ClassVar[str] = "column"
    trial_kind: ClassVar[int] = 3
    trigger_flags: ClassVar[dict[str, int]] = {"column_matched": 1}
    families: ClassVar[tuple[int, ...]] = (3,)
    required_families: ClassVar[tuple[int, ...]] = ()

    def payload(self, base, rows, family, anchors, anchor_kind):
        return {"scan_column": base["coords"][rows, 1]}

    def scan(self, case, data):
        starts = case.starts[:, :2]
        selected = case.eligible & (data["scan_column"] == self.column)
        return starts, selected.astype(np.uint8), projected_sse(case, starts)


def _prepare(prepared):
    prepared.mkdir()
    coords = np.array([[0, 0], [0, 1], [0, 2]])
    save_npz(prepared / "screen.npz", {
        "coords": coords, "sensor_coords": coords, "split": np.array([0, 1, 0]),
        "centered_median": np.zeros((1, len(coords))),
    })
    lengths = (64, 72, 80)
    left = np.full(len(lengths), -30.0)
    params = np.array([0.11, 0.17, 0.0, 15.0, 4.5])
    counts = [np.rint(8_000 * predict(start + np.arange(length), params, 3)).astype(np.uint32)
              for start, length in zip(left, lengths, strict=True)]
    hist = pack_histograms(left, counts)
    hist["test_counts"] = hist["counts"] // 3
    hist["train_counts"] = hist["counts"] - hist["test_counts"]
    save_npz(prepared / "hist.npz", hist)
    save_json(prepared / "metadata.json", {
        "sensor": "c4",
        "artifact_sha256": {name: digest(prepared / name) for name in ("screen.npz", "hist.npz")},
    })


class RefitSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepared = self.root / "prepared"
        _prepare(self.prepared)

    def _baseline(self, components=5):
        baseline = self.root / "baseline"
        fit(self.prepared, "cpu", components, baseline, batch_size=2, backend_options={"max_nfev": 1})
        return baseline

    def test_default_matches_frozen_policy_and_saved_trials(self):
        default = RefitSelection()
        self.assertEqual(default.to_policy(), read_json(FROZEN_POLICY))
        baseline = self._baseline()
        old, new = self.root / "file", self.root / "object"
        policy_path = self.root / "saved-policy.json"
        default.save_policy(policy_path)
        self.assertEqual(digest(policy_path), digest(FROZEN_POLICY))
        expected = refine(self.prepared, baseline, FROZEN_POLICY, old, scope="all")
        observed = refine(self.prepared, baseline, default, new, scope="all")
        self.assertEqual(expected["refinement_fingerprint"], observed["refinement_fingerprint"])
        self.assertEqual(expected["refinement_policy_sha256"], observed["refinement_policy_sha256"])
        self.assertEqual(expected["fits_sha256"], observed["fits_sha256"])
        self.assertEqual(expected["trials_sha256"], observed["trials_sha256"])

    def test_family_cap_disabled_strategies_and_projection_margin(self):
        baseline = self._baseline(components=3)
        relaxed = RefitSelection(selectors=(ResidualSelector(projection_margin=0), NestedSelector()))
        strict = RefitSelection(selectors=(ResidualSelector(projection_margin=0.99999),))
        disabled = RefitSelection(selectors=())
        self.assertEqual(refit_names(relaxed, (1, 3)), ("residual",))
        self.assertEqual(refit_names(relaxed, (1,)), ())
        self.assertEqual(RefitSelection.from_policy(disabled.to_policy()), disabled)
        loose_metadata = refine(self.prepared, baseline, relaxed, self.root / "relaxed", scope="all")
        strict_metadata = refine(self.prepared, baseline, strict, self.root / "strict", scope="all")
        loose_trials = loose_metadata["refinement_diagnostics"]["3"]
        strict_trials = strict_metadata["refinement_diagnostics"]["3"]
        self.assertEqual(set(loose_trials), {"residual"})
        self.assertGreater(loose_trials["residual"]["attempted"], strict_trials["residual"]["attempted"])

        output = self.root / "disabled"
        refine(self.prepared, baseline, disabled, output, scope="all")
        self.assertEqual(_read_archive(output, "trials.npz"), {})
        refined = _read_archive(output, "fits.npz")
        for key, values in _read_archive(baseline, "fits.npz").items():
            np.testing.assert_array_equal(refined[key], values, err_msg=key)
        self.assertFalse(refined["r2_triggered"].any())

    def test_custom_selector_controls_trials_and_serializes_settings(self):
        baseline = self._baseline(components=3)
        for column in (0, 2):
            selection = RefitSelection(selectors=(ColumnSelector(column),), seed=12)
            policy = selection.to_policy((1, 3))
            reconstructed = RefitSelection.from_policy(policy, (1, 3), selector_types=(ColumnSelector,))
            self.assertEqual(reconstructed, selection)
            output = self.root / f"column-{column}"
            metadata = refine(self.prepared, baseline, reconstructed, output, scope="all", record_paths=False)
            reconstructed.save_policy(output / "refinement-policy.json", (1, 3))
            trials = _read_archive(output, "trials.npz")
            np.testing.assert_array_equal(trials["g3_column_rows"], [column])
            np.testing.assert_array_equal(trials["g3_column_scan_column"], [0, 1, 2])
            self.assertEqual(metadata["refinement_config"]["policy"], policy)
            self.assertEqual(metadata["refinement_policy_sha256"], digest(output / "refinement-policy.json"))
            self.assertIsNone(metadata["prepared"])
            self.assertIsNone(metadata["baseline"])
            self.assertEqual(metadata["refinement_trial_kinds"]["column"], 3)
            self.assertEqual(metadata["refinement_trigger_flags"]["column"], {"column_matched": 1})
            implementation = policy["selectors"][0]["implementation"]
            self.assertEqual(metadata["source_sha256"][implementation], digest(Path(__file__)))

    def test_reordered_builtin_strategies_round_trip_in_order(self):
        selection = RefitSelection(selectors=(NestedSelector(), ResidualSelector()))
        policy = selection.to_policy()
        self.assertEqual(policy["version"], 2)
        self.assertEqual(RefitSelection.from_policy(policy), selection)


def refit_names(selection, families):
    return tuple(selector.name for selector in selection.active_selectors(families))
