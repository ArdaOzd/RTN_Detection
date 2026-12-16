import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.seal_study import main, seal


class StudySealTests(unittest.TestCase):
    def test_bad_arguments_do_not_echo_source_names(self):
        with (patch("sys.argv", ["seal", "out", "--unknown", "example-input"]),
              patch("sys.stderr", new_callable=io.StringIO) as log, self.assertRaises(SystemExit)):
            main()
        self.assertNotIn("example-input", log.getvalue())

    def test_inventory_and_comparison_cover_full_contents(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "arm-a", root / "arm-b"
            for folder in (a, b):
                folder.mkdir()
                np.savez(folder / "fits.npz", labels=[1, 3], score=[0.1, np.nan])
                (folder / "metrics.csv").write_text(folder.name)
            pair = ("paired", a, b)
            output = root / "inventory"
            result = seal(output, [("first", a)], [pair], {})
            self.assertTrue(result["passed"])
            inventory = output / "first.json"
            self.assertEqual(result["inventories"]["first"]["files"], 2)
            self.assertEqual(result["inventories"]["first"]["arrays"], 2)
            self.assertEqual(result["inventories"]["first"]["manifest_sha256"],
                             hashlib.sha256(inventory.read_bytes()).hexdigest())
            self.assertNotIn("metrics.csv", json.dumps(result))
            self.assertIn("metrics.csv", json.loads(inventory.read_text())["files"])
            self.assertEqual(inventory.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                seal(output, [], [pair], {})
            with self.assertRaises(ValueError):
                seal(a / "inside", [], [pair], {})
            np.savez(b / "fits.npz", labels=[1, 5], score=[0.1, np.nan])
            self.assertFalse(seal(root / "drift", [], [pair], {})["passed"])
