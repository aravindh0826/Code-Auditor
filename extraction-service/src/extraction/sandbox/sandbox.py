"""
Sandbox — runs all 4 safety checks against an uploaded archive BEFORE
a single byte gets decompressed. If run_checks() reports passed=False,
the dispatcher must not call any extractor.

Note: "isolated execution environment... capped memory, capped CPU
time, no network access" (per the pipeline doc) is an OS/process-level
guarantee — this module cannot enforce that from inside plain Python.
In production this class is expected to run inside a container/subprocess
with those OS-level limits already applied (see resource_limits() below
for the piece we CAN set from within the process).
"""
from __future__ import annotations

import os

try:
    import resource  # Unix/Mac only — not available on Windows
except ImportError:
    resource = None  # type: ignore[assignment]

from extraction.config import (
    SANDBOX_CPU_SECONDS,
    SANDBOX_MEMORY_BYTES,
    TAR_LIKE_EXTENSIONS,
    ZIP_LIKE_EXTENSIONS,
)
from extraction.models import SafetyReport
from extraction.sandbox.path_traversal import check_path_traversal
from extraction.sandbox.size_caps import check_size_caps
from extraction.sandbox.zip_bomb_check import check_zip_bomb_ratio


def apply_resource_limits() -> None:
    """
    Best-effort process-level caps. Call this once, at the very start of
    the worker process/subprocess that will actually read the archive —
    never in the main service process, since these limits apply per-process
    and are not reversible within the same process.

    No-op on Windows (the `resource` module doesn't exist there) — on
    Windows, enforce equivalent limits via Job Objects or a container
    instead, at the deployment layer rather than in this function.
    """
    if resource is None:
        import warnings

        warnings.warn(
            "apply_resource_limits() is a no-op on this platform (no `resource` "
            "module). Enforce CPU/memory limits via the container/OS layer instead.",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    resource.setrlimit(resource.RLIMIT_CPU, (SANDBOX_CPU_SECONDS, SANDBOX_CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (SANDBOX_MEMORY_BYTES, SANDBOX_MEMORY_BYTES))


def _declared_sizes_zip(archive_path: str) -> tuple[int, int, list[str]]:
    import zipfile

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        compressed = sum(i.compress_size for i in infos)
        uncompressed = sum(i.file_size for i in infos)
        names = [i.filename for i in infos if not i.is_dir()]
    return compressed, uncompressed, names


def _declared_sizes_tar(archive_path: str) -> tuple[int, int, list[str]]:
    import tarfile

    compressed = os.path.getsize(archive_path)  # tar has no per-entry compressed size
    uncompressed = 0
    names: list[str] = []
    with tarfile.open(archive_path, mode="r:*") as tf:
        for member in tf:
            if member.isfile():
                uncompressed += member.size
                names.append(member.name)
    return compressed, uncompressed, names


def run_checks(archive_path: str, scratch_dir: str) -> SafetyReport:
    """
    Entry point for the sandbox stage. Returns a SafetyReport; the
    dispatcher branches on report.passed before doing anything else.
    """
    ext = os.path.splitext(archive_path)[1].lower()

    if ext in ZIP_LIKE_EXTENSIONS or archive_path.lower().endswith((".zip", ".jar", ".apk")):
        compressed, uncompressed, names = _declared_sizes_zip(archive_path)
    elif any(archive_path.lower().endswith(e) for e in TAR_LIKE_EXTENSIONS):
        compressed, uncompressed, names = _declared_sizes_tar(archive_path)
    else:
        # RAR/7z (solid archives): true uncompressed size isn't cheaply knowable
        # up front. We check what we can (header-declared count/size where the
        # library exposes it) and lean on StreamAbortGuard during extraction
        # for the rest — see sandbox/stream_abort.py.
        compressed = os.path.getsize(archive_path)
        uncompressed, names = _declared_sizes_rar_7z(archive_path)

    report = SafetyReport(
        passed=True,
        entry_count=len(names),
        declared_uncompressed_bytes=uncompressed,
        compressed_bytes=compressed,
    )

    report.add(check_zip_bomb_ratio(compressed, uncompressed))
    report.add(check_size_caps(len(names), uncompressed))
    report.add(check_path_traversal(names, scratch_dir))

    return report


def _declared_sizes_rar_7z(archive_path: str) -> tuple[int, list[str]]:
    ext = os.path.splitext(archive_path)[1].lower()
    if ext == ".rar":
        import rarfile

        with rarfile.RarFile(archive_path) as rf:
            infos = rf.infolist()
            return sum(i.file_size for i in infos), [i.filename for i in infos if not i.is_dir()]
    elif ext == ".7z":
        import py7zr

        with py7zr.SevenZipFile(archive_path, mode="r") as zf:
            names = zf.getnames()
            # py7zr doesn't cheaply expose per-file uncompressed size without
            # reading; fall back to the archive's own compressed size * a
            # conservative multiplier isn't safe, so we rely on StreamAbortGuard
            # during actual extraction as the real backstop for this format.
            return 0, names
    return 0, []
