"""
SafetyReport — the sandbox's output. Produced BEFORE any file is written
to disk. If passed=False, the dispatcher must refuse to extract at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SafetyCheckResult:
    name: str                # e.g. "zip_bomb_ratio", "path_traversal"
    passed: bool
    detail: str = ""         # human-readable reason, especially on failure


@dataclass
class SafetyReport:
    passed: bool
    entry_count: int
    declared_uncompressed_bytes: int
    compressed_bytes: int
    checks: list[SafetyCheckResult] = field(default_factory=list)

    @property
    def compression_ratio(self) -> float:
        if self.compressed_bytes == 0:
            return float("inf")
        return self.declared_uncompressed_bytes / self.compressed_bytes

    def failed_checks(self) -> list[SafetyCheckResult]:
        return [c for c in self.checks if not c.passed]

    def add(self, result: SafetyCheckResult) -> None:
        self.checks.append(result)
        if not result.passed:
            self.passed = False

    def summary(self) -> str:
        if self.passed:
            return f"OK — {self.entry_count} entries, ratio {self.compression_ratio:.1f}x"
        reasons = "; ".join(f"{c.name}: {c.detail}" for c in self.failed_checks())
        return f"REJECTED — {reasons}"
