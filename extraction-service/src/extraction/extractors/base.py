"""
BaseExtractor — one interface, three implementations (zip, tar, rar/7z).

The dispatcher only ever talks to this interface. It never knows or
cares which concrete extractor it's holding — that's the whole point
of rejecting a single universal extractor while still keeping a single
universal *output shape*.
"""
from __future__ import annotations

import abc
import os

from extraction.models import ExtractionReport


class BaseExtractor(abc.ABC):
    """
    Subclasses implement extract() only. Everything else is provided.
    """

    #: format tag written into ExtractionReport.source_format
    format_name: str = "unknown"

    def __init__(self, archive_path: str, extraction_root: str) -> None:
        self.archive_path = archive_path
        self.extraction_root = extraction_root
        os.makedirs(self.extraction_root, exist_ok=True)

    @abc.abstractmethod
    def extract(self) -> ExtractionReport:
        """
        Run the format-specific extraction strategy and return a fully
        populated ExtractionReport. Must not raise on a single bad entry —
        record it in report.dropped / report.warnings instead and continue.

        Implementations MUST call filters.should_drop() and
        filters.is_safe_relative_path() before writing anything to disk,
        even though the sandbox already checked path traversal — defense
        in depth, since the extractor is what actually touches the
        filesystem.
        """
        raise NotImplementedError

    def _new_report(self) -> ExtractionReport:
        return ExtractionReport(
            source_format=self.format_name,
            extraction_root=self.extraction_root,
        )

    def _write_bytes(self, relative_path: str, data: bytes) -> str:
        """Helper: write bytes to extraction_root/relative_path, creating dirs."""
        dest = os.path.join(self.extraction_root, relative_path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)
        return dest
