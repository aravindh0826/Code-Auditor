#!/usr/bin/env python3
"""
Manual test tool: point at an archive, see what would be kept/dropped.

Usage:
    python scripts/run_extraction_cli.py path/to/archive.zip [--out DIR]
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

# Make this script runnable directly (py scripts/run_extraction_cli.py ...)
# without needing PYTHONPATH set or the package pip-installed first.
_SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, os.path.abspath(_SRC_DIR))

from extraction.dispatcher import ExtractionRejected, dispatch


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the extraction pipeline against one archive.")
    parser.add_argument("archive", help="Path to the archive file")
    parser.add_argument("--out", help="Extraction output directory (default: temp dir)")
    args = parser.parse_args()

    out_dir = args.out or tempfile.mkdtemp(prefix="extraction_")

    try:
        report = dispatch(args.archive, out_dir)
    except ExtractionRejected as exc:
        print("REJECTED by sandbox:")
        for check in exc.safety_report.failed_checks():
            print(f"  - {check.name}: {check.detail}")
        return 1

    print(report.summary())
    print(f"\nKept ({report.kept_count}):")
    for entry in report.kept[:20]:
        print(f"  {entry.path}  ({entry.size_bytes} bytes)")
    if report.kept_count > 20:
        print(f"  ... and {report.kept_count - 20} more")

    print(f"\nDropped ({report.dropped_count}):")
    for entry in report.dropped[:20]:
        print(f"  {entry.path}  [{entry.reason.value}] {entry.detail}")
    if report.dropped_count > 20:
        print(f"  ... and {report.dropped_count - 20} more")

    if report.warnings:
        print("\nWarnings:")
        for w in report.warnings:
            print(f"  - {w}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
