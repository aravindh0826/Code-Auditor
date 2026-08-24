"""
TAR / .tar.gz / .tar.bz2 — no central directory, so no selective-skip.
Stream entry by entry, decide keep/discard on the spot, never buffer
the whole archive in memory.
"""
from __future__ import annotations

import tarfile

from extraction.extractors.base import BaseExtractor
from extraction.filters import is_safe_relative_path, should_drop
from extraction.models import DropReason, ExtractionReport


class TarExtractor(BaseExtractor):
    format_name = "tar"

    def extract(self) -> ExtractionReport:
        report = self._new_report()

        # "r:*" auto-detects gzip/bz2/xz/plain from the stream itself.
        with tarfile.open(self.archive_path, mode="r:*") as tf:
            for member in tf:  # streaming iterator — one entry in memory at a time
                if not member.isfile():
                    continue

                entry_path = member.name
                size = member.size

                drop, reason, detail = should_drop(entry_path, size)
                if drop:
                    report.add_dropped(entry_path, reason, detail)
                    continue

                if not is_safe_relative_path(entry_path, self.extraction_root):
                    report.add_dropped(entry_path, DropReason.PATH_TRAVERSAL, entry_path)
                    continue

                extracted = tf.extractfile(member)
                if extracted is None:  # symlink, device file, etc.
                    report.add_dropped(entry_path, DropReason.PARSE_ERROR, "not a regular file stream")
                    continue

                try:
                    data = extracted.read()
                except (tarfile.TarError, OSError) as exc:
                    report.add_dropped(entry_path, DropReason.PARSE_ERROR, str(exc))
                    continue

                self._write_bytes(entry_path, data)
                report.add_kept(entry_path, len(data))

        return report
