"""
ExtractionReport — the single contract every extractor (ZIP/TAR/RAR/7z)
must produce, and the only thing the indexing team should ever need to
read to know what happened during extraction.

Lock this file down as a team before writing extractor internals — the
dispatcher and every downstream consumer depend on this exact shape.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class DropReason(str, Enum):
    IGNORED_DIR = "ignored_dir"          # node_modules/, .git/, etc.
    BINARY_EXTENSION = "binary_extension"
    SIZE_EXCEEDED = "size_exceeded"      # single file over MAX_SINGLE_FILE_BYTES
    PATH_TRAVERSAL = "path_traversal"    # should never reach here if sandbox ran first
    PARSE_ERROR = "parse_error"          # archive-internal corruption on this entry


@dataclass
class KeptEntry:
    path: str            # path relative to extraction root, as written to disk
    size_bytes: int


@dataclass
class DroppedEntry:
    path: str             # original path inside the archive
    reason: DropReason
    detail: str = ""


@dataclass
class ExtractionReport:
    source_format: str                 # "zip" | "tar" | "rar" | "7z"
    extraction_root: str               # absolute path to the normalized file tree
    kept: list[KeptEntry] = field(default_factory=list)
    dropped: list[DroppedEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def kept_count(self) -> int:
        return len(self.kept)

    @property
    def dropped_count(self) -> int:
        return len(self.dropped)

    @property
    def total_kept_bytes(self) -> int:
        return sum(e.size_bytes for e in self.kept)

    def add_kept(self, path: str, size_bytes: int) -> None:
        self.kept.append(KeptEntry(path=path, size_bytes=size_bytes))

    def add_dropped(self, path: str, reason: DropReason, detail: str = "") -> None:
        self.dropped.append(DroppedEntry(path=path, reason=reason, detail=detail))

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def summary(self) -> str:
        return (
            f"[{self.source_format}] kept {self.kept_count} files "
            f"({self.total_kept_bytes / 1024:.1f} KB), dropped {self.dropped_count} "
            f"-> {self.extraction_root}"
        )
