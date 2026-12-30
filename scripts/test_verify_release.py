#!/usr/bin/env python3
"""Tests for verify_release.py. Standard library only."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("verify_release.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_verify(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class VerifyReleaseTests(unittest.TestCase):
    def make_zip(self, directory: Path, entries: dict[str, bytes]) -> Path:
        zip_path = directory / "release.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            for name, content in entries.items():
                archive.writestr(name, content)
        return zip_path

    def test_good_zip_passes_and_reports_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = self.make_zip(
                Path(tmp),
                {
                    "README.md": b"hello\n",
                    "bin/slabllm-server.exe": b"fake exe bytes",
                    "bin/engine.dll": b"fake dll bytes",
                    "run.bat": b"@echo off\r\n",
                },
            )
            result = run_verify(
                str(zip_path),
                "--expected-sha256",
                sha256(zip_path),
                "--json",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads(result.stdout)
            self.assertTrue(report["ok"])
            self.assertEqual(report["file_count"], 4)
            self.assertEqual(report["executable_counts"][".exe"], 1)
            self.assertEqual(report["executable_counts"][".dll"], 1)
            self.assertEqual(report["executable_counts"][".bat"], 1)

    def test_hash_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = self.make_zip(Path(tmp), {"README.md": b"hello\n"})
            result = run_verify(
                str(zip_path),
                "--expected-sha256",
                "0" * 64,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Result: FAIL", result.stdout)
            self.assertIn("zip SHA256 mismatch", result.stdout)

    def test_path_traversal_entry_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = self.make_zip(
                Path(tmp),
                {
                    "README.md": b"hello\n",
                    "../escape.txt": b"nope\n",
                },
            )
            result = run_verify(str(zip_path), "--json")
            self.assertNotEqual(result.returncode, 0)
            report = json.loads(result.stdout)
            self.assertFalse(report["ok"])
            self.assertEqual(report["unsafe_entries"][0]["name"], "../escape.txt")

    def test_absolute_and_duplicate_entries_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "release.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("/tmp/escape.txt", b"nope\n")
                archive.writestr("same.txt", b"one\n")
                archive.writestr("same.txt", b"two\n")
            result = run_verify(str(zip_path), "--json")
            self.assertNotEqual(result.returncode, 0)
            report = json.loads(result.stdout)
            self.assertIn("same.txt", report["duplicate_entries"])
            self.assertTrue(report["unsafe_entries"])

    def test_sha256sums_source_dir_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = self.make_zip(root, {"README.md": b"hello\n"})
            source = root / "source"
            (source / "crates").mkdir(parents=True)
            source_file = source / "crates" / "lib.rs"
            source_file.write_text("pub fn ok() {}\n", encoding="utf-8")
            sums = root / "SHA256SUMS_SOURCE.txt"
            sums.write_text(
                f"{sha256(source_file)}  crates/lib.rs\n",
                encoding="utf-8",
            )
            result = run_verify(
                str(zip_path),
                "--sha256sums",
                str(sums),
                "--source-dir",
                str(source),
                "--json",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["sha256sums"]["matched"], 1)
            self.assertEqual(report["sha256sums"]["checked"], 1)


if __name__ == "__main__":
    unittest.main()
