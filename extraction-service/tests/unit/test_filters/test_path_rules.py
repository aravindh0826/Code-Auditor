import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from extraction.filters import is_safe_relative_path, should_drop
from extraction.models import DropReason


def test_drops_node_modules():
    drop, reason, _ = should_drop("project/node_modules/lodash/index.js")
    assert drop
    assert reason == DropReason.IGNORED_DIR


def test_drops_binary_extension():
    drop, reason, _ = should_drop("assets/logo.png")
    assert drop
    assert reason == DropReason.BINARY_EXTENSION


def test_drops_oversized_file():
    drop, reason, _ = should_drop("src/big.py", size_bytes=999_999_999)
    assert drop
    assert reason == DropReason.SIZE_EXCEEDED


def test_keeps_normal_source_file():
    drop, reason, _ = should_drop("src/main.py", size_bytes=1200)
    assert not drop
    assert reason is None


def test_path_traversal_blocked(tmp_path):
    root = str(tmp_path)
    assert not is_safe_relative_path("../../etc/passwd", root)
    assert is_safe_relative_path("src/main.py", root)
