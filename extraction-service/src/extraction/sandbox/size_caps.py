"""
Hard ceilings, independent of the ratio check — catches a huge but
"honestly" compressed archive that would still exhaust disk/memory
even though nothing about it looks like a bomb.
"""
from __future__ import annotations

from extraction.config import MAX_ENTRY_COUNT, MAX_TOTAL_UNCOMPRESSED_BYTES
from extraction.models import SafetyCheckResult


def check_size_caps(entry_count: int, declared_uncompressed_bytes: int) -> SafetyCheckResult:
    if entry_count > MAX_ENTRY_COUNT:
        return SafetyCheckResult(
            name="size_caps",
            passed=False,
            detail=f"{entry_count} entries exceeds max {MAX_ENTRY_COUNT}",
        )
    if declared_uncompressed_bytes > MAX_TOTAL_UNCOMPRESSED_BYTES:
        return SafetyCheckResult(
            name="size_caps",
            passed=False,
            detail=(
                f"{declared_uncompressed_bytes} bytes exceeds max "
                f"{MAX_TOTAL_UNCOMPRESSED_BYTES}"
            ),
        )
    return SafetyCheckResult(name="size_caps", passed=True)
