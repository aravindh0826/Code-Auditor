"""
doc_storage.py

Same role as storage.py plays for code, generalized to any document type:
a "full index" resident in DuckDB, plus a doc_skeleton table written
incrementally so the always-resident context piece is a SELECT, never a
recompute.

Migration note (SQLite -> DuckDB): search_sections() is the hot path the
API leans on hardest (it's the fallback the agent hits whenever a question
doesn't name a document directly), and it's exactly the kind of scan-many-
rows-and-score query DuckDB's vectorized columnar engine is built for. The
public interface below is unchanged — same class, same method names/
signatures — so callers (agent.py, doc_map.py, web_app.py) don't need to
change at all.

  documents      = one row per source file  (mirrors storage.files)
  sections       = one row per heading/paragraph, WITH the extracted text
                    (mirrors storage.symbols, but symbols never carried
                    text — a code symbol is just a location; a document
                    section's actual content is the thing worth indexing)
  doc_skeleton   = one row per document      (mirrors storage.folder_skeleton)
"""

from __future__ import annotations
import duckdb
import threading
import time
from dataclasses import dataclass
from typing import Optional


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    path         VARCHAR PRIMARY KEY,
    size         BIGINT NOT NULL,
    mtime        DOUBLE NOT NULL,
    content_hash VARCHAR NOT NULL,
    doc_type     VARCHAR
);

-- DuckDB has no AUTOINCREMENT keyword; a sequence + DEFAULT nextval(...)
-- is the equivalent, giving each section a stable id the same way SQLite's
-- rowid-backed AUTOINCREMENT did.
CREATE SEQUENCE IF NOT EXISTS seq_sections START 1;
CREATE TABLE IF NOT EXISTS sections (
    id         INTEGER PRIMARY KEY DEFAULT nextval('seq_sections'),
    doc        VARCHAR NOT NULL,
    title      VARCHAR NOT NULL,
    level      INTEGER NOT NULL,
    order_idx  INTEGER NOT NULL,
    text       VARCHAR NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sections_doc ON sections(doc);

CREATE TABLE IF NOT EXISTS doc_skeleton (
    doc           VARCHAR PRIMARY KEY,
    section_count INTEGER NOT NULL,
    doc_hash      VARCHAR NOT NULL,
    updated_at    DOUBLE NOT NULL
);
"""


@dataclass
class DocRow:
    path: str
    size: int
    mtime: float
    content_hash: str
    doc_type: Optional[str]


@dataclass
class Section:
    id: int
    doc: str
    title: str
    level: int
    order_idx: int
    text: str


class DocStore:
    def __init__(self, db_path: str):
        # DuckDB connections aren't safe for concurrent statement execution
        # from multiple threads any more than the old sqlite3 connection
        # was — the GUI (web_app.py) serves chat/tree/upload requests on
        # different Flask worker threads concurrently, plus a background
        # job thread for extraction+indexing, so the same explicit lock
        # from before (same rationale as cache.py's SymbolCache) still
        # guards every call in and out of the connection.
        self.conn = duckdb.connect(db_path)
        self._lock = threading.Lock()
        with self._lock:
            self.conn.execute(SCHEMA)
            self.conn.commit()

    # ---- name resolution: tolerate a model calling a tool with just the
    # filename instead of the full stored path (e.g. "hello.py" instead of
    # "_extracted/code-audit-samples (1)/hello.py") ----
    def resolve_doc(self, doc: str) -> Optional[str]:
        """Exact match first; if that fails, treat `doc` as a path suffix
        (matching regardless of OS separator style) and return the unique
        match, if there is exactly one. Returns None on no match or an
        ambiguous match (caller decides how to report that)."""
        norm = doc.replace("\\", "/").strip("/")
        with self._lock:
            rows = self.conn.execute("SELECT path FROM documents").fetchall()
        candidates = {}
        for (path,) in rows:
            np = path.replace("\\", "/")
            if np == norm:
                return path  # exact match (ignoring separator style)
            if np.endswith("/" + norm) or np.split("/")[-1] == norm:
                candidates[path] = None
        if len(candidates) == 1:
            return next(iter(candidates))
        return None

    # ---- fast-path lookup, same stat-before-hash shape as storage.py ----
    def get_doc_row(self, path: str) -> Optional[DocRow]:
        with self._lock:
            row = self.conn.execute(
                "SELECT path, size, mtime, content_hash, doc_type FROM documents WHERE path = ?",
                (path,),
            ).fetchone()
        return DocRow(*row) if row else None

    def upsert_doc(self, row: DocRow):
        with self._lock:
            self.conn.execute(
                "INSERT INTO documents (path, size, mtime, content_hash, doc_type) "
                "VALUES (?,?,?,?,?) "
                "ON CONFLICT (path) DO UPDATE SET "
                "size=excluded.size, mtime=excluded.mtime, "
                "content_hash=excluded.content_hash, doc_type=excluded.doc_type",
                (row.path, row.size, row.mtime, row.content_hash, row.doc_type),
            )

    def touch_mtime(self, path: str, mtime: float):
        with self._lock:
            self.conn.execute("UPDATE documents SET mtime = ? WHERE path = ?", (mtime, path))

    # ---- sections: replace-per-document (document is the unit of change) ----
    def replace_sections_for_doc(self, doc: str, sections: list[dict]):
        with self._lock:
            self.conn.execute("DELETE FROM sections WHERE doc = ?", (doc,))
            if sections:
                self.conn.executemany(
                    "INSERT INTO sections (doc, title, level, order_idx, text) VALUES (?,?,?,?,?)",
                    [(doc, s["title"], int(s["level"]), int(s["order_idx"]), s["text"]) for s in sections],
                )

    def headings_for_doc(self, doc: str) -> list[Section]:
        """Headings only, no text — the cheap always-queryable layer,
        equivalent to expand_folder's symbol table."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, doc, title, level, order_idx, '' FROM sections "
                "WHERE doc = ? ORDER BY order_idx",
                (doc,),
            ).fetchall()
        return [Section(*r) for r in rows]

    def get_section_text(self, doc: str, order_idx: int) -> Optional[Section]:
        """The actual content — fetched only for the specific section a
        question needs, already extracted, no re-parsing the source file."""
        with self._lock:
            row = self.conn.execute(
                "SELECT id, doc, title, level, order_idx, text FROM sections "
                "WHERE doc = ? AND order_idx = ?",
                (doc, order_idx),
            ).fetchone()
        return Section(*row) if row else None

    def get_section_by_title(self, doc: str, title: str) -> Optional[Section]:
        with self._lock:
            row = self.conn.execute(
                "SELECT id, doc, title, level, order_idx, text FROM sections "
                "WHERE doc = ? AND title = ? LIMIT 1",
                (doc, title),
            ).fetchone()
        return Section(*row) if row else None

    # ---- search: the "which document has this?" fallback for the agent ----
    def search_sections(self, query: str, limit: int = 8) -> list[Section]:
        """Keyword search across every section's title+text. Tokenizes the
        query and matches sections containing ANY of the words, ranked by
        how many distinct words matched — a single substring match on the
        whole phrase would almost never hit real text for natural-language
        queries like 'project summary'."""
        words = [w for w in query.strip().split() if w]
        if not words:
            return []

        conditions = []
        params: list = []
        for w in words:
            like = f"%{w}%"
            conditions.append("(title ILIKE ? OR text ILIKE ?)")
            params.extend([like, like])

        sql = (
            "SELECT id, doc, title, level, order_idx, text, "
            "(" + " + ".join("(CASE WHEN title ILIKE ? OR text ILIKE ? THEN 1 ELSE 0 END)" for _ in words) + ") AS score "
            "FROM sections WHERE " + " OR ".join(conditions) +
            " ORDER BY score DESC, doc, order_idx LIMIT ?"
        )
        # score-case params come first (same LIKE patterns), then the WHERE params, then limit
        score_params = params[:]  # same patterns reused for the CASE WHEN scoring
        full_params = score_params + params + [limit]

        with self._lock:
            rows = self.conn.execute(sql, full_params).fetchall()
        return [Section(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows]


    # ---- skeleton: written once per document at index time, read as-is ----
    def upsert_doc_skeleton(self, doc: str, section_count: int, doc_hash: str):
        with self._lock:
            self.conn.execute(
                "INSERT INTO doc_skeleton (doc, section_count, doc_hash, updated_at) "
                "VALUES (?,?,?,?) "
                "ON CONFLICT (doc) DO UPDATE SET "
                "section_count=excluded.section_count, doc_hash=excluded.doc_hash, "
                "updated_at=excluded.updated_at",
                (doc, section_count, doc_hash, time.time()),
            )

    def all_doc_skeletons(self) -> list[tuple]:
        with self._lock:
            return self.conn.execute(
                "SELECT doc, section_count FROM doc_skeleton ORDER BY doc"
            ).fetchall()

    # ---- removal: drop a single document or an entire folder subtree ----
    # Paths on disk are indexed with os.path.relpath, which uses the native
    # OS separator (backslash on Windows). The GUI always sends/receives
    # forward-slash paths. Rather than requiring a re-index, every match
    # here normalizes the *stored* path with replace() before comparing,
    # so a delete works regardless of which separator style is on file.
    def delete_doc(self, path: str):
        norm = path.replace("\\", "/")
        bs = "\\"
        with self._lock:
            self.conn.execute("DELETE FROM documents WHERE replace(path, ?, '/') = ?", (bs, norm))
            self.conn.execute("DELETE FROM sections WHERE replace(doc, ?, '/') = ?", (bs, norm))
            self.conn.execute("DELETE FROM doc_skeleton WHERE replace(doc, ?, '/') = ?", (bs, norm))

    def delete_docs_with_prefix(self, prefix: str):
        """Removes every document whose path is the prefix itself or sits
        underneath it (folder deletion) — one commit-worthy transaction
        across all three tables that key off `path`/`doc`."""
        norm = prefix.replace("\\", "/").rstrip("/")
        like = norm + "/%"
        bs = "\\"
        with self._lock:
            self.conn.execute(
                "DELETE FROM documents WHERE replace(path, ?, '/') = ? OR replace(path, ?, '/') LIKE ?",
                (bs, norm, bs, like),
            )
            self.conn.execute(
                "DELETE FROM sections WHERE replace(doc, ?, '/') = ? OR replace(doc, ?, '/') LIKE ?",
                (bs, norm, bs, like),
            )
            self.conn.execute(
                "DELETE FROM doc_skeleton WHERE replace(doc, ?, '/') = ? OR replace(doc, ?, '/') LIKE ?",
                (bs, norm, bs, like),
            )

    def clear_all(self):
        """Wipes every document/section/skeleton row — used by the
        'Clear workspace' reset so old uploads (e.g. leftover data
        carried over from copying/zipping the project between machines)
        can't keep polluting search results and answers forever."""
        with self._lock:
            self.conn.execute("DELETE FROM documents")
            self.conn.execute("DELETE FROM sections")
            self.conn.execute("DELETE FROM doc_skeleton")

    # ---- raw access for ad-hoc reads (e.g. the GUI's /api/tree) ----
    def query(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def commit(self):
        with self._lock:
            self.conn.commit()

    def close(self):
        with self._lock:
            self.conn.close()
