"""
doc_indexer.py

Same fast path as indexer.py, generalized from "code file -> tree-sitter"
to "any document -> registered extractor" (doc_extractors.py). The whole
point of the redesign — extract once, skip everything on unchanged
re-scans — doesn't care whether what's being extracted is a function
signature or a textbook chapter, so this mirrors indexer.py's structure
deliberately rather than reinventing it.

Four-level short-circuit per file, cheapest first:
  1. size+mtime match stored row  -> skip entirely, zero I/O
  2. hash matches stored row      -> update mtime only, skip extraction
  3. hash found in content cache  -> reuse cached sections (only for
                                      content that passes is_cacheable)
  4. otherwise                    -> actually run the extractor

This is what "take time to extract once, then answer instantly" means
concretely: steps 1-3 are what make every run after the first one fast.

DOCUMENT-TYPE GATE (this is what actually changed): by default this only
indexes extensions with a real extractor registered in doc_extractors.py
(.pdf, .md, .markdown, .docx, .txt). Everything else — .html, .js, .json,
.css, .py, .yml, config/build/generated files, etc. — is skipped, not
indexed as plaintext paragraphs. Extracted archives (from
index_from_archive.py / index_my_docs.py) routinely contain this stuff
mixed in with your actual documents; indexing it as "paragraphs" bloats
the skeleton, adds noise to search results, and burns extra tool-call
rounds (and therefore extra LLM latency) on content nobody asked about.
Set CE_INDEX_ALL_AS_TEXT=1 to restore the old "index anything decodable
as text" behavior if you actually want that.
"""

from __future__ import annotations
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from doc_storage import DocStore, DocRow
from doc_extractors import extractor_for, EXTRACTOR_REGISTRY
import context_config as cfg
from cache import SymbolCache, is_cacheable

SKIP_DIRS = {"__pycache__", ".git", "venv", ".venv", "node_modules", ".mypy_cache"}
SKIP_EXTS = {".zip", ".rar", ".7z", ".tar", ".gz", ".exe", ".dll", ".so",
             ".png", ".jpg", ".jpeg", ".gif", ".mp4", ".mp3", ".bin"}

SECTION_FIELDS = ["title", "level", "order_idx", "text"]


@dataclass
class DocIndexStats:
    files_seen: int = 0
    files_skipped_stat: int = 0
    files_skipped_hash: int = 0
    files_skipped_not_document: int = 0   # new — the noise-reduction gate
    files_from_cache: int = 0
    files_extracted: int = 0
    files_unreadable: int = 0
    elapsed_seconds: float = 0.0
    errors: list = None          # list of (path, message) — added for diagnosis

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index_documents(root_dir: str, store: DocStore, cache: SymbolCache, on_step=None) -> DocIndexStats:
    """on_step(dict), optional: fired once per file as it's actually
    processed (extracted or pulled from cache), so a caller can show live
    per-file progress instead of only the final aggregate stats."""
    if on_step is None:
        on_step = lambda _evt: None

    stats = DocIndexStats()
    t0 = time.time()

    to_extract: list[tuple] = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in SKIP_EXTS:
                continue
            if not cfg.INDEX_ALL_AS_TEXT and ext not in EXTRACTOR_REGISTRY:
                stats.files_skipped_not_document += 1
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root_dir)
            stats.files_seen += 1

            st = os.stat(full)
            stored = store.get_doc_row(rel)

            if stored and stored.size == st.st_size and stored.mtime == st.st_mtime:
                continue  # level 1: nothing changed, zero reads

            try:
                with open(full, "rb") as f:
                    content = f.read()
            except OSError:
                stats.files_unreadable += 1
                continue
            content_hash = _hash_bytes(content)

            if stored and stored.content_hash == content_hash:
                store.touch_mtime(rel, st.st_mtime)  # level 2: touched, not changed
                stats.files_skipped_hash += 1
                continue

            to_extract.append((full, rel, content_hash, ext, st))

    on_step({"stage": "index", "phase": "scanned", "seen": stats.files_seen,
             "to_process": len(to_extract), "skipped_unchanged": stats.files_skipped_hash})

    def work(item):
        full, rel, content_hash, ext, st = item
        cached = cache.get(f"doc:{content_hash}") if is_cacheable(rel) else None
        if cached is not None:
            sections = [{**s, "level": int(s["level"]), "order_idx": int(s["order_idx"])}
                        for s in cached]
            from_cache, error = True, None
        else:
            try:
                extractor = extractor_for(full)
                sections = extractor(full)
                error = None
            except Exception as e:
                sections, error = [], str(e)
            if error is None and is_cacheable(rel):
                cache.put(f"doc:{content_hash}", sections, "sections", SECTION_FIELDS)
            from_cache = False
        return rel, ext.lstrip(".") or "text", st, content_hash, sections, from_cache, error

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(work, item): item for item in to_extract}
        for future in as_completed(futures):
            rel, doc_type, st, content_hash, sections, from_cache, error = future.result()
            if error is not None:
                stats.files_unreadable += 1
                stats.errors.append((rel, error))
                on_step({"stage": "index", "phase": "error", "file": rel, "error": error})
                continue
            store.upsert_doc(DocRow(rel, st.st_size, st.st_mtime, content_hash, doc_type))
            store.replace_sections_for_doc(rel, sections)
            doc_hash = _hash_bytes(
                "|".join(f"{s['order_idx']}:{s['title']}" for s in sections).encode()
            )
            store.upsert_doc_skeleton(rel, len(sections), doc_hash)
            if from_cache:
                stats.files_from_cache += 1
            else:
                stats.files_extracted += 1
            on_step({
                "stage": "index", "phase": "file_done", "file": rel, "doc_type": doc_type,
                "sections": len(sections), "from_cache": from_cache,
            })
    store.commit()

    stats.files_skipped_stat = stats.files_seen - len(to_extract) - stats.files_skipped_hash
    stats.elapsed_seconds = time.time() - t0
    return stats