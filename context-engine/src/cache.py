"""
cache.py

Content-addressed cache (section 6), keyed by exact content hash — used by
both the code indexer (cached symbol tables) and the document indexer
(cached section tables). Hits across different files/uploads that happen
to share identical content, not just re-runs of the same one.

Migration note (SQLite -> DuckDB): this table is a plain key/value lookup
by content_hash, so DuckDB's columnar scanning doesn't buy much here on its
own — the win is that it now shares the same embedded engine (and the same
.db file format conventions) as storage.py/doc_storage.py, so the whole
project talks to one database technology instead of two. Public interface
(get/put/close) is unchanged.

Storage format is TOON, not JSON — the same shape that gets served into
context. Writing a cache entry means "extract once, keep it in the exact
form it'll be handed to the model," so a cache hit is a straight string
fetch, not fetch-then-reformat.

Deliberately NOT global-by-default: is_cacheable() below is the scoping
decision from the original privacy note — only content that looks
vendored/generated/boilerplate is eligible for cross-upload reuse. A
user's own textbook or proprietary source file is content-hash-deduped
within their own session (via the indexer's level-2 hash check) but never
written here, so it's never something a cache hit could expose to anyone
else.
"""

from __future__ import annotations
import re
import duckdb
import threading
from typing import Optional

from toon import toon_table, decode_table


VENDORED_PATH_PATTERNS = [
    re.compile(r"(^|/)(vendor|vendored|third_party|node_modules)/"),
    re.compile(r"(^|/)dist/"),
    re.compile(r"(^|/)build/"),
    re.compile(r"\.min\.(js|css)$"),
    re.compile(r"(^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|"
               r"Cargo\.lock|poetry\.lock|Gemfile\.lock)$"),
    re.compile(r"(^|/)(LICENSE|LICENSE\.txt|LICENSE\.md|NOTICE)$", re.IGNORECASE),
    re.compile(r"(^|/)generated/"),
    re.compile(r"\.g\.(py|dart|go)$"),          # common "generated" suffixes
    re.compile(r"_pb2\.py$"),                    # protobuf-generated
]


def is_cacheable(rel_path: str) -> bool:
    """True only for content that looks vendored/generated/boilerplate —
    the scoping rule from the handoff's privacy note, not a blanket-global
    cache. Personal documents (textbooks, notes, proprietary source) are
    never written here."""
    return any(p.search(rel_path) for p in VENDORED_PATH_PATTERNS)


class SymbolCache:
    """Generic content-addressed cache: hash -> TOON table string. Works
    for code symbol rows (name,file,line,type) or document section rows
    (title,level,order_idx,text) — caller supplies the field list, this
    class doesn't care what the fields mean."""

    def __init__(self, db_path: str):
        # DuckDB connections aren't thread-safe for concurrent statement
        # execution any more than the old sqlite3 connection was — both
        # indexer.py and doc_indexer.py call get()/put() from inside a
        # ThreadPoolExecutor worker (parsing/extraction is the parallel
        # stage), so this connection is genuinely shared across threads
        # and the explicit lock is still required.
        self.conn = duckdb.connect(db_path)
        self._lock = threading.Lock()
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS symbol_cache ("
            "content_hash VARCHAR PRIMARY KEY, toon VARCHAR NOT NULL)"
        )
        self.conn.commit()
        self.hits = 0
        self.misses = 0

    def get(self, content_hash: str) -> Optional[list[dict]]:
        with self._lock:
            row = self.conn.execute(
                "SELECT toon FROM symbol_cache WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        _name, rows = decode_table(row[0])
        return rows

    def put(self, content_hash: str, rows: list[dict], table_name: str, fields: list[str]):
        toon = toon_table(table_name, rows, fields)
        with self._lock:
            self.conn.execute(
                "INSERT INTO symbol_cache (content_hash, toon) VALUES (?, ?) "
                "ON CONFLICT (content_hash) DO UPDATE SET toon = excluded.toon",
                (content_hash, toon),
            )
            self.conn.commit()

    def close(self):
        self.conn.close()
