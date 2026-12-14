"""Integrity checks for the Git-only and external portions of the archive."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.verify_results_archive import paper_records, verify


class ArchiveTests(unittest.TestCase):
    def test_nested_inventory(self):
        item = {"path": "nested/file", "bytes": 1, "sha256": "a" * 64}
        self.assertEqual(list(paper_records({"cameras": [{"entries": [item]}]})), [(item["path"], item)])

    def test_missing_and_modified_files_fail(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            item = {"bytes": 1, "sha256": hashlib.sha256(b"a").hexdigest()}
            index = folder / "archive-index.json"
            index.write_text(json.dumps({"report": item}))
            self.assertFalse(verify(folder, compact=True))
            (folder / "report").write_bytes(b"a")
            self.assertTrue(verify(folder, compact=True))
            (folder / "report").write_bytes(b"b")
            self.assertFalse(verify(folder, compact=True))
            index.write_text(json.dumps({"../other": item}))
            with self.assertRaises(ValueError):
                verify(folder, compact=True)
