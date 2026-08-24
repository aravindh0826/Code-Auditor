"""
Incremental abort mid-stream — for solid-compressed formats you can't
know the real uncompressed size until you unpack it, so a single ratio
check up front isn't enough. This wraps decompression with a running
byte counter and raises the moment a threshold is crossed, instead of
decompressing fully and checking after.

Usage (inside a RAR/7z extraction loop):

    guard = StreamAbortGuard(max_bytes=MAX_TOTAL_UNCOMPRESSED_BYTES)
    for chunk in decompress_stream(...):
        guard.add(len(chunk))   # raises StreamAbortError past the cap
        out.write(chunk)
"""
from __future__ import annotations

from extraction.config import STREAM_CHECK_INTERVAL_BYTES


class StreamAbortError(RuntimeError):
    """Raised when a decompressing stream crosses its byte budget."""


class StreamAbortGuard:
    def __init__(self, max_bytes: int, check_interval_bytes: int = STREAM_CHECK_INTERVAL_BYTES) -> None:
        self.max_bytes = max_bytes
        self.check_interval_bytes = check_interval_bytes
        self._total = 0
        self._since_last_check = 0

    def add(self, chunk_size: int) -> None:
        self._total += chunk_size
        self._since_last_check += chunk_size

        if self._since_last_check < self.check_interval_bytes:
            return  # avoid checking on every tiny chunk — batch the comparisons

        self._since_last_check = 0
        if self._total > self.max_bytes:
            raise StreamAbortError(
                f"decompressed {self._total} bytes, exceeding cap of {self.max_bytes} "
                "— aborting mid-stream"
            )

    @property
    def total_bytes(self) -> int:
        return self._total
