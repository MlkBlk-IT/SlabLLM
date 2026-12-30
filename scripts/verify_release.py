#!/usr/bin/env python3
"""Verify a SlabLLM release zip without extracting or executing it.

Standard library only. No network access. The bundle is opened as a zip
archive for metadata inspection only; no entry is extracted or run.

Examples:
    python scripts/verify_release.py SlabStack.zip \
        --expected-sha256 7da006ea276d1fd7a66376f000b75fda39b5e6058b042536db29a1b010074649

    python scripts/verify_release.py SlabStack.zip \
        --sha256sums SHA256SUMS_SOURCE.txt --source-dir source --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath

EXECUTABLE_SUFFIXES = {
    ".bat",
    ".cmd",
    ".com",
    ".dll",
    ".dylib",
    ".exe",
    ".msi",
    ".ps1",
    ".sh",
    ".so",
}
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
SUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})[ \t]+\*?(.+?)\s*$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entry_problems(name: str) -> list[str]:
    """Return path safety problems for one zip entry name."""
    problems: list[str] = []
    normalized = name.replace("\\", "/")

    if not normalized or normalized == ".":
        problems.append("empty entry name")
        return problems
    if normalized.startswith("/") or PurePosixPath(normalized).is_absolute():
        problems.append("absolute POSIX path")
    if PureWindowsPath(name).is_absolute() or re.match(r"^[A-Za-z]:", name):
        problems.append("absolute Windows path")
    if ".." in PurePosixPath(normalized).parts:
        problems.append("path traversal component '..'")
    if "\x00" in name:
        problems.append("NUL byte in entry name")
    return problems


def is_symlink(info: zipfile.ZipInfo) -> bool:
    """Detect a Unix symlink stored in a zip entry, when metadata allows."""
    mode = (info.external_attr >> 16) & 0xFFFF
    return bool(mode) and stat.S_ISLNK(mode)


def has_unix_exec_bit(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0xFFFF
    return bool(mode & 0o111)


def parse_sha256sums(path: Path) -> tuple[list[tuple[str, str]], list[str]]:
    entries: list[tuple[str, str]] = []
    errors: list[str] = []
    for number, raw_line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = SUM_LINE_RE.match(line)
        if not match:
            errors.append(f"{path}:{number}: cannot parse SHA256SUMS line")
            continue
        entries.append((match.group(1).lower(), match.group(2).strip()))
    return entries, errors


def verify(args: argparse.Namespace) -> dict:
    zip_path = Path(args.zip)
    failures: list[str] = []
    warnings: list[str] = []

    report: dict = {
        "ok": False,
        "zip": str(zip_path),
        "zip_size_bytes": None,
        "zip_sha256": None,
        "expected_sha256": args.expected_sha256.lower()
        if args.expected_sha256
        else None,
        "entry_count": 0,
        "file_count": 0,
        "directory_count": 0,
        "uncompressed_bytes": 0,
        "compressed_entry_bytes": 0,
        "duplicate_entries": [],
        "unsafe_entries": [],
        "symlink_entries": [],
        "executable_counts": {},
        "executable_entries": [],
        "unix_executable_bit_count": 0,
        "sha256sums": None,
        "failures": failures,
        "warnings": warnings,
    }

    if args.expected_sha256 and not SHA256_RE.match(args.expected_sha256):
        failures.append("--expected-sha256 is not a 64 character hex SHA256 value")
    if not zip_path.is_file():
        failures.append(f"zip file not found: {zip_path}")
        return report

    report["zip_size_bytes"] = zip_path.stat().st_size
    report["zip_sha256"] = sha256_file(zip_path)

    if args.expected_sha256 and SHA256_RE.match(args.expected_sha256):
        if report["zip_sha256"] != args.expected_sha256.lower():
            failures.append(
                "zip SHA256 mismatch: "
                f"expected {args.expected_sha256.lower()}, got {report['zip_sha256']}"
            )

    try:
        archive = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        failures.append(f"cannot open zip archive: {exc}")
        return report

    with archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        report["entry_count"] = len(infos)
        report["file_count"] = sum(1 for info in infos if not info.is_dir())
        report["directory_count"] = sum(1 for info in infos if info.is_dir())
        report["uncompressed_bytes"] = sum(info.file_size for info in infos)
        report["compressed_entry_bytes"] = sum(info.compress_size for info in infos)

        duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
        report["duplicate_entries"] = duplicates
        if duplicates:
            failures.append(f"duplicate zip entries: {', '.join(duplicates)}")

        executable_counts: Counter[str] = Counter()
        for info in infos:
            problems = entry_problems(info.filename)
            if problems:
                report["unsafe_entries"].append(
                    {"name": info.filename, "problems": problems}
                )
            if is_symlink(info):
                report["symlink_entries"].append(info.filename)
            if not info.is_dir() and has_unix_exec_bit(info):
                report["unix_executable_bit_count"] += 1

            suffix = PurePosixPath(info.filename.replace("\\", "/")).suffix.lower()
            if not info.is_dir() and suffix in EXECUTABLE_SUFFIXES:
                executable_counts[suffix] += 1
                report["executable_entries"].append(info.filename)

        report["executable_counts"] = dict(sorted(executable_counts.items()))
        report["executable_entries"].sort()

        if report["unsafe_entries"]:
            failures.append(
                "unsafe zip entry paths: "
                + ", ".join(item["name"] for item in report["unsafe_entries"])
            )
        if report["symlink_entries"]:
            failures.append(
                "symlink zip entries: " + ", ".join(report["symlink_entries"])
            )

    if args.sha256sums:
        sums_path = Path(args.sha256sums)
        sums_report = {
            "path": str(sums_path),
            "source_dir": str(args.source_dir) if args.source_dir else None,
            "entries": 0,
            "checked": 0,
            "matched": 0,
            "missing": [],
            "mismatched": [],
            "unchecked": [],
            "parse_errors": [],
        }
        report["sha256sums"] = sums_report

        if not sums_path.is_file():
            failures.append(f"SHA256SUMS file not found: {sums_path}")
        else:
            entries, parse_errors = parse_sha256sums(sums_path)
            sums_report["entries"] = len(entries)
            sums_report["parse_errors"] = parse_errors
            failures.extend(parse_errors)

            source_dir = Path(args.source_dir) if args.source_dir else None
            if source_dir is not None and not source_dir.is_dir():
                failures.append(f"source directory not found: {source_dir}")
                source_dir = None

            for expected, relative_name in entries:
                problems = entry_problems(relative_name)
                if problems:
                    failures.append(
                        f"unsafe SHA256SUMS path {relative_name!r}: "
                        + ", ".join(problems)
                    )
                    continue

                candidate: Path | None = None
                if source_dir is not None:
                    candidate = source_dir / Path(
                        *PurePosixPath(relative_name.replace("\\", "/")).parts
                    )
                elif Path(relative_name).name == zip_path.name:
                    candidate = zip_path

                if candidate is None:
                    sums_report["unchecked"].append(relative_name)
                    continue
                if not candidate.is_file():
                    sums_report["missing"].append(relative_name)
                    failures.append(f"SHA256SUMS file missing: {relative_name}")
                    continue

                sums_report["checked"] += 1
                actual = sha256_file(candidate)
                if actual == expected:
                    sums_report["matched"] += 1
                else:
                    sums_report["mismatched"].append(
                        {
                            "path": relative_name,
                            "expected": expected,
                            "actual": actual,
                        }
                    )
                    failures.append(f"SHA256 mismatch for {relative_name}")

            if sums_report["unchecked"]:
                warnings.append(
                    "SHA256SUMS entries not checked without --source-dir: "
                    f"{len(sums_report['unchecked'])}"
                )
    elif args.source_dir:
        warnings.append("--source-dir has no effect without --sha256sums")

    report["ok"] = not failures
    return report


def print_plain(report: dict) -> None:
    print("SlabLLM release verification")
    print(f"Result: {'PASS' if report['ok'] else 'FAIL'}")
    print(f"Zip: {report['zip']}")
    print(f"Zip size bytes: {report['zip_size_bytes']}")
    print(f"Zip SHA256: {report['zip_sha256']}")
    if report["expected_sha256"]:
        print(f"Expected SHA256: {report['expected_sha256']}")
    print(f"Entries: {report['entry_count']}")
    print(f"Files: {report['file_count']}")
    print(f"Directories: {report['directory_count']}")
    print(f"Uncompressed bytes: {report['uncompressed_bytes']}")
    print(f"Compressed entry bytes: {report['compressed_entry_bytes']}")
    print(f"Duplicate entries: {len(report['duplicate_entries'])}")
    print(f"Unsafe entries: {len(report['unsafe_entries'])}")
    print(f"Symlink entries: {len(report['symlink_entries'])}")
    print(f"Unix executable bit entries: {report['unix_executable_bit_count']}")
    if report["executable_counts"]:
        counts = ", ".join(
            f"{suffix}={count}"
            for suffix, count in report["executable_counts"].items()
        )
        print(f"Executable inventory: {counts}")
    else:
        print("Executable inventory: none")

    sums = report["sha256sums"]
    if sums:
        print(
            "SHA256SUMS: "
            f"{sums['matched']}/{sums['checked']} checked matched, "
            f"{len(sums['missing'])} missing, "
            f"{len(sums['mismatched'])} mismatched, "
            f"{len(sums['unchecked'])} unchecked"
        )

    for warning in report["warnings"]:
        print(f"Warning: {warning}")
    for failure in report["failures"]:
        print(f"Failure: {failure}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify a release zip by hash and metadata only. "
            "No extraction, no execution, no network."
        )
    )
    parser.add_argument("zip", help="Path to the release zip file")
    parser.add_argument(
        "--expected-sha256",
        help="Expected SHA256 hex digest for the zip file",
    )
    parser.add_argument(
        "--sha256sums",
        help="Optional SHA256SUMS format file to verify",
    )
    parser.add_argument(
        "--source-dir",
        help=(
            "Directory that SHA256SUMS paths are relative to. "
            "Without it, only an entry matching the zip filename is checked."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON instead of plain text",
    )
    args = parser.parse_args(argv)

    report = verify(args)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_plain(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
