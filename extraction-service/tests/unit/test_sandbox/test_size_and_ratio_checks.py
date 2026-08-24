import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from extraction.sandbox.size_caps import check_size_caps
from extraction.sandbox.zip_bomb_check import check_zip_bomb_ratio


def test_ratio_check_passes_normal_archive():
    result = check_zip_bomb_ratio(compressed_bytes=10_000, declared_uncompressed_bytes=30_000)
    assert result.passed


def test_ratio_check_flags_bomb():
    result = check_zip_bomb_ratio(compressed_bytes=2_000, declared_uncompressed_bytes=5_000_000_000)
    assert not result.passed


def test_ratio_check_skips_tiny_archives():
    result = check_zip_bomb_ratio(compressed_bytes=10, declared_uncompressed_bytes=100_000)
    assert result.passed  # too small to judge — hard caps still apply separately


def test_size_caps_flag_too_many_entries():
    result = check_size_caps(entry_count=999_999, declared_uncompressed_bytes=1000)
    assert not result.passed


def test_size_caps_flag_too_large_total():
    result = check_size_caps(entry_count=10, declared_uncompressed_bytes=10_000_000_000)
    assert not result.passed


def test_size_caps_pass_normal_case():
    result = check_size_caps(entry_count=500, declared_uncompressed_bytes=5_000_000)
    assert result.passed
