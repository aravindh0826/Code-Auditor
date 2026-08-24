"""
index_from_archive.py

Stage 03 bridge: extraction-service's ExtractionReport -> context-engine's
DocStore index.

Pipeline:
    archive bytes
       -> extraction.dispatcher.dispatch()      [sandbox + format extraction]
       -> ExtractionReport (kept/dropped files, already safety-checked)
       -> doc_indexer.index_documents()         [your existing fast-path indexer]
       -> persistent DocStore, ready for agent.py to query

This zip ships extraction-service as a sibling folder of this project
(context-engine/ and extraction-service/ both live under the same parent
folder you unzip this into), so the default EXTRACTION_SERVICE_SRC path
below should work as-is. If you move either project, update that path.

PDF FIX (was a known gotcha, now handled automatically):
extraction-service/src/extraction/config.py has ".pdf" in
DROP_FILE_EXTENSIONS by default — it was built for a source-code-archive
auditor, where PDFs are binary noise like images. Since this script's
whole job is indexing documents (PDFs very much included), it removes
".pdf" from that set at runtime, in-memory, right after import — see
_allow_document_extensions() below. This only affects the current
Python process; it does NOT edit config.py on disk, so the
extraction-service package itself, and any other script/use case
(e.g. a source-code auditor) importing it fresh, is unaffected.
"""

import argparse
import os
import sys
import tempfile
from storage import IndexStore
from indexer import index_repo

CODE_DB_PATH = os.path.join(os.path.dirname(__file__), "code_index.db")

# --- wire up the second project's src/ dir -----------------------------
# Default assumes the two projects are siblings, e.g.:
#   .../context-engine/src/index_from_archive.py   (this file)
#   .../extraction-service/src/extraction/...
EXTRACTION_SERVICE_SRC = os.path.join(
    os.path.dirname(__file__), "..", "..", "extraction-service", "src"
)
sys.path.insert(0, os.path.abspath(EXTRACTION_SERVICE_SRC))

from extraction import config as extraction_config
from extraction.dispatcher import ExtractionRejected, dispatch
from extraction.models import DropReason

from doc_storage import DocStore
from cache import SymbolCache
from doc_indexer import index_documents

# Document extensions this pipeline exists to index — never drop these at
# the extraction stage, even though extraction-service's default config
# treats them as binary noise for its original (code-auditor) use case.
# In-place mutation of the SET OBJECT (not reassignment), so the effect
# is visible everywhere that already did `from extraction.config import
# DROP_FILE_EXTENSIONS` (path_rules.py) — see docstring above.
_DOC_EXTS_TO_KEEP = {".pdf"}


def _allow_document_extensions():
    extraction_config.DROP_FILE_EXTENSIONS.difference_update(_DOC_EXTS_TO_KEEP)


_allow_document_extensions()

# Same persistent db your agent.py reads from — must match exactly.
DB_PATH = os.path.join(os.path.dirname(__file__), "docs_index.db")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "docs_cache.db")

# Extensions your doc pipeline actually cares about indexing.
DOC_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt"}


def _report_lost_documents(report) -> list:
    """Defensive cross-check, kept even after the PDF fix above: which
    dropped entries were document types the indexing stage would have
    cared about? Should normally be empty now — if it isn't, something
    else (size cap, path-traversal guard, an IGNORED_DIR match) dropped
    the file, and the printed reason below will say what."""
    lost = []
    for entry in report.dropped:
        ext = os.path.splitext(entry.path)[1].lower()
        if ext in DOC_EXTENSIONS:
            lost.append(entry)
    return lost


def index_archive(archive_path: str, extraction_root: str | None = None):
    out_dir = extraction_root or tempfile.mkdtemp(prefix="extraction_")

    try:
        report = dispatch(archive_path, out_dir)
    except ExtractionRejected as exc:
        print("REJECTED by sandbox — nothing was extracted, nothing to index:")
        for check in exc.safety_report.failed_checks():
            print(f"  - {check.name}: {check.detail}")
        return None

    print(report.summary())

    lost = _report_lost_documents(report)
    if lost:
        print(
            f"\n\u26a0 {len(lost)} document file(s) were dropped during extraction "
            f"(not the .pdf rule — that's already patched — likely the "
            f"size cap or a path/safety check):"
        )
        for entry in lost:
            print(f"    {entry.path}  ({entry.reason})")
        print("  These will NOT be searchable.\n")

    store = DocStore(DB_PATH)
    cache = SymbolCache(CACHE_PATH)

    stats = index_documents(out_dir, store, cache)

    print("=== Indexing stage ===")
    print(f"  files seen:       {stats.files_seen}")
    print(f"  newly extracted:  {stats.files_extracted}")
    print(f"  from cache:       {stats.files_from_cache}")
    print(f"  skipped (stat):   {stats.files_skipped_stat}")
    print(f"  skipped (hash):   {stats.files_skipped_hash}")
    print(f"  skipped (not a document type — see CE_INDEX_ALL_AS_TEXT): {stats.files_skipped_not_document}")
    print(f"  unreadable:       {stats.files_unreadable}")
    if stats.errors:
        print("  unreadable files and why:")
        for path, msg in stats.errors[:15]:
            print(f"    {path}: {msg}")

    store.commit()
    store.close()

    code_store = IndexStore(CODE_DB_PATH)
    code_stats = index_repo(out_dir, code_store, cache)
    print("=== Code symbol indexing stage ===")
    print(f"  files seen:   {code_stats.files_seen}")
    print(f"  parsed:       {code_stats.files_parsed}")
    print(f"  from cache:   {code_stats.files_from_cache}")

    code_store.commit()
    code_store.close()
    cache.close()

    return stats, code_stats
    

    


def main():
    parser = argparse.ArgumentParser(
        description="Extract an archive (sandboxed) and index its documents."
    )
    parser.add_argument("archive", help="Path to the .zip/.tar/.rar/.7z file")
    parser.add_argument(
        "--out", help="Extraction output directory (default: temp dir, kept)"
    )
    args = parser.parse_args()
    index_archive(args.archive, args.out)


if __name__ == "__main__":
    main()
