"""
Dispatcher — the only entry point downstream code should call.

Runs the sandbox first. If it fails, extraction never starts. If it
passes, sniffs the format and routes to the matching extractor. Every
branch converges on the same ExtractionReport shape.
"""
from __future__ import annotations

import os

from extraction.config import RAR_7Z_EXTENSIONS, TAR_LIKE_EXTENSIONS, ZIP_LIKE_EXTENSIONS
from extraction.extractors import BaseExtractor, RarSevenZExtractor, TarExtractor, ZipExtractor
from extraction.models import ExtractionReport, SafetyReport
from extraction.sandbox import run_checks


class ExtractionRejected(Exception):
    """Raised when the sandbox rejects an archive. Carries the SafetyReport."""

    def __init__(self, safety_report: SafetyReport) -> None:
        self.safety_report = safety_report
        super().__init__(safety_report.summary())


def _pick_extractor(archive_path: str) -> type[BaseExtractor]:
    lower = archive_path.lower()

    if any(lower.endswith(ext) for ext in ZIP_LIKE_EXTENSIONS):
        return ZipExtractor
    if any(lower.endswith(ext) for ext in TAR_LIKE_EXTENSIONS):
        return TarExtractor
    if any(lower.endswith(ext) for ext in RAR_7Z_EXTENSIONS):
        return RarSevenZExtractor

    raise ValueError(f"Unrecognized archive format: {archive_path}")


def dispatch(archive_path: str, extraction_root: str) -> ExtractionReport:
    """
    Full stage 01 + 02: sandbox, then format-aware extraction.

    Raises ExtractionRejected if the sandbox rejects the archive —
    callers should catch this and surface safety_report.summary() to
    the user rather than a raw stack trace.
    """
    scratch_dir = extraction_root  # sandbox path checks resolve against this
    os.makedirs(scratch_dir, exist_ok=True)

    safety_report = run_checks(archive_path, scratch_dir)
    if not safety_report.passed:
        raise ExtractionRejected(safety_report)

    extractor_cls = _pick_extractor(archive_path)
    extractor = extractor_cls(archive_path, extraction_root)
    return extractor.extract()
