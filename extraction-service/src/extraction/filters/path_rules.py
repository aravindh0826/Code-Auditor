"""
One set of drop rules, shared by every extractor.

ZIP applies these BEFORE decompressing (filter-then-extract).
TAR applies these per-entry, on the fly, while streaming.
RAR/7z apply these AFTER full extraction (extract-then-prune).

Different point in the pipeline, same rules — that's what keeps
kept/dropped counts consistent across formats.
"""
from __future__ import annotations

import posixpath

from extraction.config import DROP_DIR_NAMES, DROP_FILE_EXTENSIONS, MAX_SINGLE_FILE_BYTES
from extraction.models import DropReason


def should_drop(entry_path: str, size_bytes: int | None = None) -> tuple[bool, DropReason | None, str]:
    """
    Decide whether an archive entry should be dropped.

    entry_path is the path AS STORED IN THE ARCHIVE (forward slashes,
    archive-relative). Returns (drop: bool, reason, detail).
    """
    normalized = entry_path.replace("\\", "/").strip("/")
    parts = normalized.split("/")

    # Rule 1: any path segment matching an ignored directory name
    for part in parts[:-1]:  # exclude the filename itself
        if part in DROP_DIR_NAMES:
            return True, DropReason.IGNORED_DIR, f"under '{part}/'"

    # Rule 2: extension-based binary/asset filtering
    ext = posixpath.splitext(normalized)[1].lower()
    if ext in DROP_FILE_EXTENSIONS:
        return True, DropReason.BINARY_EXTENSION, f"extension '{ext}'"

    # Rule 3: oversized single file
    if size_bytes is not None and size_bytes > MAX_SINGLE_FILE_BYTES:
        return True, DropReason.SIZE_EXCEEDED, f"{size_bytes} bytes"

    return False, None, ""


def is_safe_relative_path(entry_path: str, extraction_root: str) -> bool:
    """
    Zip-slip guard: resolve entry_path against extraction_root and confirm
    the result is still inside extraction_root. Use this in the sandbox AND
    again defensively in each extractor right before writing a file.
    """
    import os

    normalized = entry_path.replace("\\", "/").lstrip("/")
    resolved = os.path.realpath(os.path.join(extraction_root, normalized))
    root_resolved = os.path.realpath(extraction_root)
    return resolved == root_resolved or resolved.startswith(root_resolved + os.sep)
