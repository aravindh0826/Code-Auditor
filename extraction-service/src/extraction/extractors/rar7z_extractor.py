"""
RAR / 7z — solid compression usually blocks selective decompression
(file #40 needs the decoder state from files #1-39 first). Header
enumeration is still cheap, so: enumerate -> extract fully -> prune
afterward.

This is deliberately the most expensive branch — see pipeline doc,
"Convergence" section, for why it gets its own path instead of being
forced through ZIP's or TAR's logic.
"""
from __future__ import annotations

import os
import stat

from extraction.extractors.base import BaseExtractor
from extraction.filters import is_safe_relative_path, should_drop
from extraction.models import DropReason, ExtractionReport


class RarSevenZExtractor(BaseExtractor):
    format_name = "rar_7z"

    def extract(self) -> ExtractionReport:
        report = self._new_report()
        ext = os.path.splitext(self.archive_path)[1].lower()

        if ext == ".rar":
            entry_names = self._extract_rar()
        elif ext == ".7z":
            entry_names = self._extract_7z()
        else:
            report.warn(f"unrecognized extension for RAR/7z extractor: {ext}")
            return report

        # Prune pass — everything is already on disk, walk it and delete
        # what shouldn't have survived. Solid compression meant we couldn't
        # skip decompressing these up front, only remove them after.
        for entry_path in entry_names:
            abs_path = os.path.join(self.extraction_root, entry_path)
            if not os.path.isfile(abs_path):
                continue

            size = os.path.getsize(abs_path)
            drop, reason, detail = should_drop(entry_path, size)

            if not drop and not is_safe_relative_path(entry_path, self.extraction_root):
                drop, reason, detail = True, DropReason.PATH_TRAVERSAL, entry_path

            if drop:
                self._force_remove(abs_path)
                report.add_dropped(entry_path, reason, detail)
            else:
                report.add_kept(entry_path, size)

        self._remove_empty_dirs(self.extraction_root)
        return report

    def _extract_rar(self) -> list[str]:
        try:
            import rarfile
        except ImportError as exc:
            raise RuntimeError(
                "rarfile package (and the `unrar` binary) is required for .rar archives"
            ) from exc

        names: list[str] = []
        with rarfile.RarFile(self.archive_path) as rf:
            # Header-chain enumeration (MAIN_HEAD -> FILE_HEAD per entry) is
            # cheap even in solid archives — this is just a list, no decompress.
            for info in rf.infolist():
                if info.is_dir():
                    continue
                names.append(info.filename)
            # Full extraction — solid mode means we can't selectively pull
            # individual files without walking prior entries' decoder state.
            rf.extractall(self.extraction_root)
        return names

    def _extract_7z(self) -> list[str]:
        try:
            import py7zr
        except ImportError as exc:
            raise RuntimeError("py7zr package is required for .7z archives") from exc

        with py7zr.SevenZipFile(self.archive_path, mode="r") as zf:
            # py7zr exposes per-file names cheaply via getnames(); full
            # extractall() is the practical path since py7zr's public API
            # doesn't expose 7z's solid-block boundaries for partial reads.
            names = zf.getnames()
            zf.extractall(path=self.extraction_root)
        return names

    @staticmethod
    def _force_remove(path: str) -> None:
        """
        Delete a file even if it's read-only. Git object files under
        .git/objects/ are written read-only by design (Windows especially
        enforces this at the filesystem level) — a plain os.remove() raises
        PermissionError on those. Clear the read-only bit first, then delete.
        """
        try:
            os.remove(path)
        except PermissionError:
            os.chmod(path, stat.S_IWRITE)
            os.remove(path)

    @staticmethod
    def _remove_empty_dirs(root: str) -> None:
        for dirpath, dirnames, filenames in os.walk(root, topdown=False):
            if not dirnames and not filenames and dirpath != root:
                try:
                    os.rmdir(dirpath)
                except OSError:
                    pass
