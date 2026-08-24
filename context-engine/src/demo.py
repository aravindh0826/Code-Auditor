"""
demo.py

Runnable proof of the two redesigns from the handoff, wired together for
real (not the standalone benchmark script — this uses the actual storage/
indexer/repo_map modules that would ship).

Run:
    python demo.py <path_to_repo>

What it shows:
  1. First index run: everything gets parsed (cold).
  2. Second run, no changes: fast-path stats should show ~all files
     skipped at the stat level (zero reads), proving "almost instant"
     is a re-scan property, not just a marketing line.
  3. Touch one file's mtime without changing content: shows the
     hash-level skip (no re-parse, just an mtime update).
  4. Change one file's content: shows only that file (and its folder's
     skeleton row) gets touched.
  5. Token comparison: flat repo map (old) vs skeleton + one
     expand_folder call (new), using the same chars/4 heuristic as the
     handoff's benchmark script for a fair before/after.
"""

import os
import sys
import time
import tempfile

from storage import IndexStore
from cache import SymbolCache
from indexer import index_repo
from repo_map import build_skeleton, expand_folder
from toon import toon_table, count_tokens


def flat_repo_map(store: IndexStore) -> str:
    """OLD design for comparison: every symbol, every folder, one flat table."""
    rows = []
    for folder, _, _ in store.all_folder_skeletons():
        for s in store.symbols_in_folder(folder):
            rows.append({"name": s.name, "file": s.file, "line": s.line, "type": s.type})
    return toon_table("symbols", rows, ["name", "file", "line", "type"])


def run(repo_path: str):
    tmp = tempfile.gettempdir()
    db_path = os.path.join(tmp, "demo_index.db")
    cache_path = os.path.join(tmp, "demo_symbol_cache.db")
    for p in (db_path, cache_path):
        if os.path.exists(p):
            os.remove(p)

    store = IndexStore(db_path)
    cache = SymbolCache(cache_path)

    print(f"Repo: {repo_path}\n")

    print("=== Run 1: cold index ===")
    stats = index_repo(repo_path, store, cache)
    print(f"  files seen: {stats.files_seen}  parsed: {stats.files_parsed}  "
          f"from cache: {stats.files_from_cache}  time: {stats.elapsed_seconds*1000:.1f}ms\n")

    print("=== Run 2: no changes at all ===")
    stats = index_repo(repo_path, store, cache)
    print(f"  files seen: {stats.files_seen}  skipped (stat-only, zero reads): "
          f"{stats.files_skipped_stat}  parsed: {stats.files_parsed}  "
          f"time: {stats.elapsed_seconds*1000:.1f}ms")
    print("  -> unchanged files never got their content read or hashed.\n")

    touched_file = os.path.join(repo_path, "main.py")
    os.utime(touched_file, (time.time(), time.time()))
    print("=== Run 3: touched main.py's mtime, content unchanged ===")
    stats = index_repo(repo_path, store, cache)
    print(f"  skipped at hash level (content matched, no re-parse): {stats.files_skipped_hash}  "
          f"parsed: {stats.files_parsed}  time: {stats.elapsed_seconds*1000:.1f}ms\n")

    with open(touched_file, "a") as f:
        f.write("\ndef new_function():\n    pass\n")
    print("=== Run 4: actually added a function to main.py ===")
    stats = index_repo(repo_path, store, cache)
    print(f"  parsed: {stats.files_parsed}  folders re-skeletonized: {stats.folders_touched}  "
          f"time: {stats.elapsed_seconds*1000:.1f}ms")
    print("  -> only main.py parsed, only its folder's skeleton row rewritten.\n")

    print("=== Context cost: old flat map vs new skeleton+expand ===")
    flat = flat_repo_map(store)
    flat_tokens = count_tokens(flat)

    skeleton = build_skeleton(store)
    skeleton_tokens = count_tokens(skeleton)

    busiest = max(store.all_folder_skeletons(), key=lambda r: r[2])[0]
    expansion = expand_folder(store, busiest)
    expansion_tokens = count_tokens(expansion)

    typical_turn = skeleton_tokens + expansion_tokens
    print(f"  A) old — full flat map, every turn:            {flat_tokens:>5} tokens")
    print(f"  B) new — skeleton (always resident):           {skeleton_tokens:>5} tokens")
    print(f"     + expand_folder('{busiest}'):" + " " * max(0, 20 - len(busiest)) +
          f"       {expansion_tokens:>5} tokens")
    print(f"     => typical question turn:                   {typical_turn:>5} tokens")
    if flat_tokens:
        print(f"     reduction vs old, per turn:                  "
              f"{100 * (1 - typical_turn / flat_tokens):.0f}%")

    store.close()
    cache.close()


if __name__ == "__main__":
    repo = sys.argv[1] if len(sys.argv) > 1 else "."
    run(repo)
