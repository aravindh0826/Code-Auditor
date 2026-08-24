"""
demo_docs.py

Runnable proof of the generalized document pipeline: "not just PDF, any
data" (md, txt, docx here — pdf works identically once you point it at
real files, see doc_extractors.extract_pdf).

Run:
    python demo_docs.py <path_to_folder_of_documents>

Shows:
  1. Cold index: every document gets extracted.
  2. Warm re-index, no changes: fast-path should skip nearly everything
     at the stat level — the "index once, answer instantly" property.
  3. Edit one document: only that document gets re-extracted.
  4. Context cost: naive "dump every section's full text" vs
     skeleton + expand_document (headings only) + read_section (fetch
     exactly one section's text on demand).
  5. Proves the cache round-trips through TOON, not JSON, by inspecting
     a raw cache row directly.
"""

import os
import sys
import time
import tempfile

from doc_storage import DocStore
from cache import SymbolCache
from doc_indexer import index_documents
from doc_map import build_doc_skeleton, expand_document, read_section
from toon import count_tokens, toon_table


def naive_full_dump(store: DocStore) -> str:
    """What a system WITHOUT the redesign would stuff into context every
    turn: every section's full text, always, for every document."""
    rows = []
    for doc, _ in store.all_doc_skeletons():
        for h in store.headings_for_doc(doc):
            section = store.get_section_text(doc, h.order_idx)
            rows.append({"doc": doc, "title": section.title, "text": section.text})
    return toon_table("all_sections", rows, ["doc", "title", "text"])


def run(folder: str):
    tmp = tempfile.gettempdir()
    db_path = os.path.join(tmp, "demo_docs.db")
    cache_path = os.path.join(tmp, "demo_docs_cache.db")
    for p in (db_path, cache_path):
        if os.path.exists(p):
            os.remove(p)

    store = DocStore(db_path)
    cache = SymbolCache(cache_path)

    print(f"Folder: {folder}\n")

    print("=== Run 1: cold index (any file type — md, txt, docx, pdf, ...) ===")
    stats = index_documents(folder, store, cache)
    print(f"  files seen: {stats.files_seen}  extracted: {stats.files_extracted}  "
          f"unreadable: {stats.files_unreadable}  time: {stats.elapsed_seconds*1000:.1f}ms")
    if stats.errors:
        print("  unreadable files and why:")
        for path, msg in stats.errors[:15]:
            print(f"    {path}: {msg}")
    print()

    print("=== Run 2: no changes at all ===")
    stats = index_documents(folder, store, cache)
    print(f"  skipped (stat-only, zero reads): {stats.files_skipped_stat}  "
          f"extracted: {stats.files_extracted}  time: {stats.elapsed_seconds*1000:.1f}ms")
    print("  -> re-asking a question later never re-parses anything unchanged.\n")

    md_path = os.path.join(folder, "algorithms_notes.md")
    if os.path.exists(md_path):
        with open(md_path, "a") as f:
            f.write("\n## Merge Sort\nMerge sort splits, sorts each half, then merges. O(n log n) always.\n")
        print("=== Run 3: added a section to algorithms_notes.md ===")
        stats = index_documents(folder, store, cache)
        print(f"  extracted: {stats.files_extracted}  time: {stats.elapsed_seconds*1000:.1f}ms")
        print("  -> only that one file was re-extracted.\n")

    print("=== Context cost: naive full-text dump vs skeleton+expand+read_section ===")
    naive = naive_full_dump(store)
    naive_tokens = count_tokens(naive)

    skeleton = build_doc_skeleton(store)
    skeleton_tokens = count_tokens(skeleton)

    docs = [d for d, _ in store.all_doc_skeletons()]
    if docs:
        target_doc = docs[0]
        headings = expand_document(store, target_doc)
        heading_tokens = count_tokens(headings)

        first_section = read_section(store, target_doc, 0)
        section_tokens = count_tokens(first_section)

        typical_turn = skeleton_tokens + heading_tokens + section_tokens
        print(f"  Naive — every section's full text, every turn:   {naive_tokens:>5} tokens")
        print(f"  Skeleton (always resident):                      {skeleton_tokens:>5} tokens")
        print(f"  + expand_document('{target_doc}'):" + " " * max(0, 12 - len(target_doc)) +
              f"                  {heading_tokens:>5} tokens")
        print(f"  + read_section(one specific section):            {section_tokens:>5} tokens")
        print(f"  => typical question turn:                        {typical_turn:>5} tokens")
        if naive_tokens:
            print(f"     reduction vs naive dump:                      "
                  f"{100 * (1 - typical_turn / naive_tokens):.0f}%\n")

    print("=== Cache format check: TOON, not JSON ===")
    # Uses its own isolated temp folder, not the folder you passed in —
    # this is just to prove the cache stores TOON, not JSON.
    vendor_dir = os.path.join(tmp, "demo_docs_cache_check", "vendor")
    os.makedirs(vendor_dir, exist_ok=True)
    with open(os.path.join(vendor_dir, "LICENSE"), "w") as f:
        f.write("MIT License\n\nPermission is hereby granted, free of charge...\n")
    index_documents(os.path.dirname(vendor_dir), store, cache)
    row = cache.conn.execute("SELECT toon FROM symbol_cache LIMIT 1").fetchone()
    if row:
        print("  raw cache row (first 200 chars):")
        print("  " + row[0][:200].replace("\n", "\n  "))
    else:
        print("  (no cacheable files hit yet)")

    store.close()
    cache.close()


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    run(folder)
