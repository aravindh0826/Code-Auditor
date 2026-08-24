"""
index_my_docs.py

Indexes a folder of documents. Any archive files found (.zip/.tar/.rar/.7z)
are first extracted (sandboxed, via extraction-service) into a sibling
_extracted/ subfolder, then everything — loose files and extracted files —
gets indexed together in one persistent, non-destructive pass.
"""

import os
import shutil
import sys

EXTRACTION_SERVICE_SRC = os.path.join(
    os.path.dirname(__file__), "..", "..", "extraction-service", "src"
)
sys.path.insert(0, os.path.abspath(EXTRACTION_SERVICE_SRC))

from extraction import config as extraction_config
from extraction.dispatcher import ExtractionRejected, dispatch

from doc_storage import DocStore
from cache import SymbolCache
from doc_indexer import index_documents
from storage import IndexStore
from indexer import index_repo

# extraction-service drops ".pdf" by default (built for a code-archive
# auditor, where PDFs are binary noise). This pipeline exists to index
# documents, PDFs included, so un-drop it here — in-memory only, this
# process, same rationale as index_from_archive.py.
extraction_config.DROP_FILE_EXTENSIONS.discard(".pdf")

_DATA_DIR = os.environ.get("CE_DATA_DIR", os.path.dirname(__file__))
os.makedirs(_DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(_DATA_DIR, "docs_index.db")
CACHE_PATH = os.path.join(_DATA_DIR, "docs_cache.db")
ARCHIVE_EXTS = {".zip", ".tar", ".rar", ".7z", ".gz"}
CODE_DB_PATH = os.path.join(_DATA_DIR, "code_index.db")


def _extract_archives(folder: str, on_step=None, store=None, code_store=None) -> None:
    """on_step(dict) is called with small progress events as extraction
    happens, so a caller (e.g. the GUI) can stream them live instead of
    only seeing the final aggregate stats. Optional — defaults to a no-op
    so the CLI path (main(), below) is unaffected.

    BUGFIX: `dispatch()` extracts INTO `out_dir` but never clears it
    first — it only ever adds/overwrites files, it doesn't remove ones
    that used to be there. Re-uploading an edited archive under the same
    filename (same stem, different contents — e.g. a file was removed
    from the zip) used to leave the old extracted files sitting in
    `_extracted/<stem>/` forever: still on disk, still in the index,
    still answerable by the agent, even though they're no longer in the
    archive you just uploaded. Clearing `out_dir` before every extraction
    makes it reflect exactly the current archive's contents. `store`/
    `code_store`, if given, also get the matching stale DB rows removed
    (same prefix-delete `/api/entry` uses) so nothing lingers in the
    index either — passed in by web_app.py; the plain-CLI path passes
    the None default and relies on disk state alone, which is fine since
    there are no pre-existing stores to clean yet on that path."""
    if on_step is None:
        on_step = lambda _evt: None

    extracted_root = os.path.join(folder, "_extracted")
    archives = []
    for dirpath, dirnames, filenames in os.walk(folder):
        if "_extracted" in dirpath.split(os.sep):
            continue
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in ARCHIVE_EXTS:
                archives.append((dirpath, fname))

    if not archives:
        return

    on_step({"stage": "extract", "phase": "start", "count": len(archives)})

    for dirpath, fname in archives:
        archive_path = os.path.join(dirpath, fname)
        stem = os.path.splitext(fname)[0]
        out_dir = os.path.join(extracted_root, stem)

        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir, ignore_errors=True)
            prefix = "/".join(["_extracted", stem])
            if store is not None:
                store.delete_docs_with_prefix(prefix)
            if code_store is not None:
                code_store.delete_files_with_prefix(prefix)
        os.makedirs(out_dir, exist_ok=True)

        on_step({"stage": "extract", "phase": "sandbox", "archive": fname})
        try:
            report = dispatch(archive_path, out_dir)
        except ExtractionRejected as exc:
            failed = [c.name for c in exc.safety_report.failed_checks()]
            on_step({"stage": "extract", "phase": "rejected", "archive": fname, "checks": failed})
            print(f"  REJECTED: {failed}")
            continue

        on_step({
            "stage": "extract",
            "phase": "done",
            "archive": fname,
            "format": report.source_format,
            "kept": len(report.kept),
            "dropped": len(report.dropped),
            "kept_paths": [e.path for e in report.kept[:500]],
        })
        print(f"extracting: {fname}")
        print(f"  kept={len(report.kept)} dropped={len(report.dropped)}")

    on_step({"stage": "extract", "phase": "finished"})


def main():
    if len(sys.argv) < 2:
        print("Usage: python index_my_docs.py <folder_to_index>")
        sys.exit(1)

    folder = sys.argv[1]
    if not os.path.isdir(folder):
        print(f"Not a folder: {folder}")
        sys.exit(1)

    store = DocStore(DB_PATH)
    cache = SymbolCache(CACHE_PATH)
    code_store = IndexStore(CODE_DB_PATH)

    _extract_archives(folder, store=store, code_store=code_store)

    stats = index_documents(folder, store, cache)

    print(f"Folder: {folder}")
    print(f"  files seen:       {stats.files_seen}")
    print(f"  skipped (stat):   {stats.files_skipped_stat}")
    print(f"  skipped (hash):   {stats.files_skipped_hash}")
    print(f"  skipped (not a document type — see CE_INDEX_ALL_AS_TEXT): {stats.files_skipped_not_document}")
    print(f"  from cache:       {stats.files_from_cache}")
    print(f"  newly extracted:  {stats.files_extracted}")
    print(f"  unreadable:       {stats.files_unreadable}")
    if stats.errors:
        print("  unreadable files and why:")
        for path, msg in stats.errors[:15]:
            print(f"    {path}: {msg}")

    store.commit()
    store.close()
    code_stats = index_repo(folder, code_store, cache)
    print(f"  code files parsed: {code_stats.files_parsed}  from cache: {code_stats.files_from_cache}")
    code_store.commit()
    code_store.close()

    cache.close()


if __name__ == "__main__":
    main()