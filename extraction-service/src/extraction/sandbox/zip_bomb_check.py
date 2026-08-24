"""
Zip-bomb detection — compares the archive's OWN declared sizes
(compressed vs uncompressed) before touching any real data.
"""
from __future__ import annotations

from extraction.config import MAX_COMPRESSION_RATIO, MIN_COMPRESSED_SIZE_FOR_RATIO_CHECK
from extraction.models import SafetyCheckResult


def check_zip_bomb_ratio(compressed_bytes: int, declared_uncompressed_bytes: int) -> SafetyCheckResult:
    if compressed_bytes < MIN_COMPRESSED_SIZE_FOR_RATIO_CHECK:
        # Too small for the ratio to be meaningful either way — hard caps
        # (size_caps.py) still apply regardless.
        return SafetyCheckResult(name="zip_bomb_ratio", passed=True, detail="skipped (archive too small)")

    ratio = declared_uncompressed_bytes / max(compressed_bytes, 1)
    if ratio > MAX_COMPRESSION_RATIO:
        return SafetyCheckResult(
            name="zip_bomb_ratio",
            passed=False,
            detail=f"ratio {ratio:.1f}x exceeds max {MAX_COMPRESSION_RATIO}x",
        )
    return SafetyCheckResult(name="zip_bomb_ratio", passed=True, detail=f"ratio {ratio:.1f}x")
