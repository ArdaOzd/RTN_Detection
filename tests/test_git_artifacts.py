"""Exercise the staged artifact check in isolated Git repositories."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_git_artifacts.py"
FITS_HEADER = b"SIMPLE  =                    T".ljust(80)


class GitArtifactTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = Path(folder.name)
        self.env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        self.git("init", "-q")

    def run_command(self, *args, check=False):
        return subprocess.run(
            args, cwd=self.repo, env=self.env, capture_output=True, text=True, check=check
        )

    def git(self, *args, check=True):
        return self.run_command(
            "git", "-c", "user.name=Artifact Fixture", "-c", "user.email=fixture@example.org",
            "-c", "commit.gpgSign=false", *args, check=check,
        )

    def write(self, name, data):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def stage(self, name, data):
        self.write(name, data)
        self.git("add", "--force", "--", name)

    def check_staged(self):
        return self.run_command(sys.executable, CHECKER)

    def test_allowed_compact_evidence_and_templates(self):
        self.stage("results/study/manifest.json", b'{"frames": 24}\n')
        self.stage("results/study/counts.csv", b"mode,count\nimage,24\n")
        self.stage("output/plot.png", b"\x89PNG\r\n\x1a\nfixture")
        self.stage(".config.example", b"key=<value>\n")
        self.stage(".env.production.sample", b"key=<value>\n")
        self.assertEqual(self.check_staged().returncode, 0)

    def test_blocks_forced_fits_names_and_redacts_paths(self):
        self.stage(".gitignore", b"*.FIT\n*.FiTs.GZ\n*.fTs.xz\n*.fz\n")
        for extension in ("FIT", "FiTs.GZ", "fTs.xz", "fz"):
            self.stage(f"marked\tfixture\nname.{extension}", b"dummy payload")
        result = self.check_staged()
        self.assertEqual(result.returncode, 1)
        self.assertIn("FITS filename (4)", result.stderr)
        self.assertNotIn("marked", result.stderr + result.stdout)
        self.assertNotIn("dummy payload", result.stderr + result.stdout)

    def test_uses_staged_content_for_disguised_fits(self):
        self.stage("staged.txt", FITS_HEADER)
        self.write("staged.txt", b"working tree is now plain text")
        self.stage("unstaged.txt", b"staged version is plain text")
        self.write("unstaged.txt", FITS_HEADER)
        result = self.check_staged()
        self.assertEqual(result.returncode, 1)
        self.assertIn("FITS header in staged blob (1)", result.stderr)

    def test_blocks_local_settings_and_binary_formats(self):
        for name in (".config", "nested/.CONFIG.local", "nested/.ENV", ".env.production"):
            self.stage(name, b"private fixture value")
        for name in ("arrays.npy", "nested/run.NPZ", "raw.HDF5", "pack.tar.gz", "run.zarr/chunk"):
            self.stage(name, b"fixture data")
        result = self.check_staged()
        self.assertEqual(result.returncode, 1)
        self.assertIn("local configuration or environment file (4)", result.stderr)
        self.assertIn("generated binary or archive filename (5)", result.stderr)
        self.assertNotIn("private fixture value", result.stderr + result.stdout)

    def test_result_size_uses_uncompressed_git_blob_size(self):
        allowed = self.write("results/compact.html", b"")
        blocked = self.write("nested/output/oversized.html", b"")
        for path, size in ((allowed, 10 * 1024 * 1024), (blocked, 10 * 1024 * 1024 + 1)):
            with path.open("wb") as file:
                file.truncate(size)
            self.git("add", "--", path)
        result = self.check_staged()
        self.assertEqual(result.returncode, 1)
        self.assertIn("result or output blob over 10 MiB (1)", result.stderr)

    def test_checks_rename_destinations_and_skips_deletions(self):
        self.stage("legacy.FITS", b"fixture text")
        self.stage("removed.FITS", b"fixture text")
        self.stage("renamed.txt", b"fixture text")
        self.git("-c", "core.hooksPath=/dev/null", "commit", "-qm", "Legacy fixtures")
        self.git("mv", "legacy.FITS", "legacy.txt")
        self.git("rm", "removed.FITS")
        self.assertEqual(self.check_staged().returncode, 0)
        self.git("mv", "renamed.txt", "renamed.FITS")
        result = self.check_staged()
        self.assertEqual(result.returncode, 1)
        self.assertIn("FITS filename (1)", result.stderr)

    def test_hook_checks_staged_project_memory(self):
        for relative in (".githooks/pre-commit", "scripts/check_git_artifacts.py",
                         "scripts/check_project_memory.py"):
            destination = self.repo / relative
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(ROOT / relative, destination)
        self.stage("MEMORY.md", b"password=fixture_placeholder\n")
        self.write("MEMORY.md", b"Public project notes.\n")
        result = self.git("-c", "core.hooksPath=.githooks", "commit", "-qm", "Check hook", check=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn("MEMORY.md:1: credential", result.stderr + result.stdout)
        self.assertNotIn("fixture_placeholder", result.stderr + result.stdout)
        self.git("add", "--", "MEMORY.md")
        self.git("-c", "core.hooksPath=.githooks", "commit", "-qm", "Check clean hook")


if __name__ == "__main__":
    unittest.main()
