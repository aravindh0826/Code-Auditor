import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from extraction.dispatcher import dispatch


def _make_test_zip(path: str) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("src/main.py", "print('hello world')\n")
        zf.writestr("src/utils.py", "def helper():\n    return 1\n")
        zf.writestr("node_modules/lodash/index.js", "// should be dropped\n")
        zf.writestr("assets/logo.png", b"\x89PNG\r\n\x1a\nfakepngdata")
        zf.writestr(".git/HEAD", "ref: refs/heads/main\n")


def test_end_to_end_zip_extraction():
    with tempfile.TemporaryDirectory() as tmpdir:
        archive_path = os.path.join(tmpdir, "sample.zip")
        _make_test_zip(archive_path)

        out_dir = os.path.join(tmpdir, "extracted")
        report = dispatch(archive_path, out_dir)

        kept_paths = {e.path for e in report.kept}
        dropped_paths = {e.path for e in report.dropped}

        assert kept_paths == {"src/main.py", "src/utils.py"}
        assert "node_modules/lodash/index.js" in dropped_paths
        assert "assets/logo.png" in dropped_paths
        assert ".git/HEAD" in dropped_paths

        assert os.path.isfile(os.path.join(out_dir, "src", "main.py"))
        assert not os.path.exists(os.path.join(out_dir, "node_modules"))
