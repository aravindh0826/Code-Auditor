"""
Path traversal ("zip slip") — entry names containing ../ sequences
designed to write outside the scratch directory.

This is the sandbox-stage check (runs against every declared entry
name up front, before extraction starts). Each extractor ALSO calls
filters.is_safe_relative_path() again per-entry as defense in depth —
the sandbox check alone doesn't stop a malformed extractor from
writing somewhere it shouldn't.
"""
from __future__ import annotations

from extraction.filters import is_safe_relative_path
from extraction.models import SafetyCheckResult


def check_path_traversal(entry_names: list[str], scratch_dir: str) -> SafetyCheckResult:
    offenders = [name for name in entry_names if not is_safe_relative_path(name, scratch_dir)]
    if offenders:
        preview = ", ".join(offenders[:3])
        more = f" (+{len(offenders) - 3} more)" if len(offenders) > 3 else ""
        return SafetyCheckResult(
            name="path_traversal",
            passed=False,
            detail=f"{len(offenders)} unsafe path(s): {preview}{more}",
        )
    return SafetyCheckResult(name="path_traversal", passed=True)
