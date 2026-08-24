"""
ZIP / JAR / APK — the fastest path: read the central directory (free,
no decompression), filter first, decompress only what survives.
"""
from __future__ import annotations

import zipfile

from extraction.extractors.base import BaseExtractor
from extraction.filters import is_safe_relative_path, should_drop
from extraction.models import DropReason, ExtractionReport


class ZipExtractor(BaseExtractor):
    format_name = "zip"

    def extract(self) -> ExtractionReport:
        report = self._new_report()

        with zipfile.ZipFile(self.archive_path, "r") as zf:
            # Central directory read — instant, no decompression yet.
            infos = zf.infolist()

            for info in infos:
                if info.is_dir():
                    continue

                entry_path = info.filename
                size = info.file_size

                drop, reason, detail = should_drop(entry_path, size)
                if drop:
                    report.add_dropped(entry_path, reason, detail)
                    continue

                if not is_safe_relative_path(entry_path, self.extraction_root):
                    report.add_dropped(entry_path, DropReason.PATH_TRAVERSAL, entry_path)
                    continue

                try:
                    data = zf.read(info)  # decompress only survivors
                except (zipfile.BadZipFile, RuntimeError) as exc:
                    report.add_dropped(entry_path, DropReason.PARSE_ERROR, str(exc))
                    continue

                self._write_bytes(entry_path, data)
                report.add_kept(entry_path, len(data))

        return report
