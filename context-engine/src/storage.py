"""
storage.py

The "full index" (section 03 of the handoff) — now DuckDB-resident instead
of SQLite, touched only on tool calls (grep/find_definition/expand_folder),
never dumped into context wholesale.

Migration note (SQLite -> DuckDB): DuckDB is an in-process OLAP engine that
scans columns in vectorized batches instead of row-by-row, so symbol/file
lookups over a large indexed codebase resolve faster and the API layer that
parses tool-call results spends less time waiting on the store. It's still
a single embedded file (no server), so nothing else about how this class is
used changes — same method names, same call sites in indexer.py/repo_map.py.

Design point this exists to serve: the repo map / skeleton must be a cheap
SELECT, not a recomputation. So this module also owns a `folder_skeleton`
table that's updated incrementally, one folder at a time, right after that
folder is (re)indexed — never rebuilt from scratch on every query.

THREAD SAFETY: DuckDB connections aren't safe for concurrent statement
execution from multiple threads any more than the old sqlite3 connection
was — web_app.py serves chat/tree/upload requests on different Flask
worker threads concurrently, plus a background job thread for
extraction+indexing, all sharing the one IndexStore instance. Every method
below that touches self.conn is guarded by self._lock (an RLock, since a
couple of methods call other locked methods on the same instance — plain
Lock would deadlock on that re-entry). This mirrors the same pattern (and
the same rationale) already used in doc_storage.py and cache.py.
"""

from __future__ import annotations
import duckdb
import hashlib
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional


SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path         VARCHAR PRIMARY KEY,
    folder       VARCHAR NOT NULL,
    size         BIGINT NOT NULL,
    mtime        DOUBLE NOT NULL,
    content_hash VARCHAR NOT NULL,
    language     VARCHAR,
    tier         VARCHAR,
    content      VARCHAR
);
CREATE INDEX IF NOT EXISTS idx_files_folder ON files(folder);

-- DuckDB has no AUTOINCREMENT keyword; a sequence + DEFAULT nextval(...)
-- is the equivalent. `id` is never read back out (Symbol below doesn't
-- carry it), it only exists so each row has a stable identity.
CREATE SEQUENCE IF NOT EXISTS seq_symbols START 1;
CREATE TABLE IF NOT EXISTS symbols (
    id     INTEGER PRIMARY KEY DEFAULT nextval('seq_symbols'),
    name   VARCHAR NOT NULL,
    file   VARCHAR NOT NULL,
    folder VARCHAR NOT NULL,
    line   INTEGER NOT NULL,
    type   VARCHAR NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_folder ON symbols(folder);
CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file);

-- One row per folder. This is the thing served into context every turn.
-- Rewritten only for the folders that actually changed on a given index run.
CREATE TABLE IF NOT EXISTS folder_skeleton (
    folder       VARCHAR PRIMARY KEY,
    file_count   INTEGER NOT NULL,
    symbol_count INTEGER NOT NULL,
    folder_hash  VARCHAR NOT NULL,
    updated_at   DOUBLE NOT NULL
);
"""


@dataclass
class FileRow:
    path: str
    folder: str
    size: int
    mtime: float
    content_hash: str
    language: Optional[str]
    tier: Optional[str] = None
    content: Optional[str] = None


@dataclass
class Symbol:
    name: str
    file: str
    folder: str
    line: int
    type: str


class IndexStore:
    """Thin wrapper around the DuckDB full index for one repo."""

    def __init__(self, db_path: str):
        self.conn = duckdb.connect(db_path)
        self._lock = threading.RLock()
        with self._lock:
            self.conn.execute(SCHEMA)
            self._migrate()
            self.conn.commit()

    def _migrate(self):
        """Pre-existing DuckDB files created before tier/content existed
        won't have those columns yet — CREATE TABLE IF NOT EXISTS above is
        a no-op on an already-existing table, so add them here instead.
        Caller (`__init__`) already holds the lock."""
        existing = {
            row[0]
            for row in self.conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'files'"
            ).fetchall()
        }
        if "tier" not in existing:
            self.conn.execute("ALTER TABLE files ADD COLUMN tier VARCHAR")
        if "content" not in existing:
            self.conn.execute("ALTER TABLE files ADD COLUMN content VARCHAR")

    def delete_file(self, path: str):
        """Removes one file's row and symbols. Mirrors
        DocStore.delete_doc — normalizes separators the same way, since a
        path can be stored with either style depending on which OS/tool
        wrote it."""
        norm = path.replace("\\", "/")
        bs = "\\"
        with self._lock:
            self.conn.execute("DELETE FROM files WHERE replace(path, ?, '/') = ?", (bs, norm))
            self.conn.execute("DELETE FROM symbols WHERE replace(file, ?, '/') = ?", (bs, norm))
            self._refresh_folder_skeletons({os.path.dirname(norm) or "."})

    def delete_files_with_prefix(self, prefix: str):
        """Removes every file whose path is the prefix itself or sits
        underneath it (folder deletion) — mirrors
        DocStore.delete_docs_with_prefix."""
        norm = prefix.replace("\\", "/").rstrip("/")
        like = norm + "/%"
        bs = "\\"
        with self._lock:
            affected_folders = {
                row[0] for row in self.conn.execute(
                    "SELECT DISTINCT folder FROM files "
                    "WHERE replace(path, ?, '/') = ? OR replace(path, ?, '/') LIKE ?",
                    (bs, norm, bs, like),
                ).fetchall()
            }
            self.conn.execute(
                "DELETE FROM files WHERE replace(path, ?, '/') = ? OR replace(path, ?, '/') LIKE ?",
                (bs, norm, bs, like),
            )
            self.conn.execute(
                "DELETE FROM symbols WHERE replace(file, ?, '/') = ? OR replace(file, ?, '/') LIKE ?",
                (bs, norm, bs, like),
            )
            affected_folders.add(norm)
            self._refresh_folder_skeletons(affected_folders)

    def _refresh_folder_skeletons(self, folders: set[str]):
        """Recomputes (or removes) the folder_skeleton row for each given
        folder after a delete, so expand_folder/the code skeleton in the
        system prompt don't keep reporting files/symbols that no longer
        exist. Caller already holds the lock (RLock allows the re-entry
        into symbols_in_folder/upsert_folder_skeleton below)."""
        for folder in folders:
            remaining = self.symbols_in_folder(folder)
            files_left = self.conn.execute(
                "SELECT COUNT(*) FROM files WHERE folder = ?", (folder,)
            ).fetchone()[0]
            if files_left == 0 and not remaining:
                self.conn.execute("DELETE FROM folder_skeleton WHERE folder = ?", (folder,))
                continue
            folder_hash = hashlib.sha256(
                "|".join(sorted(f"{s.file}:{s.name}:{s.line}" for s in remaining)).encode()
            ).hexdigest()
            self.upsert_folder_skeleton(
                folder=folder, file_count=files_left,
                symbol_count=len(remaining), folder_hash=folder_hash,
            )

    def all_files(self) -> list[tuple]:
        """Every indexed code file — (path, language, size) — used by the
        UI's tree view so files that only went through the CODE pipeline
        (not the document pipeline) still show up in the sidebar."""
        with self._lock:
            return self.conn.execute(
                "SELECT path, language, size FROM files ORDER BY path"
            ).fetchall()

    # ---- fast-path lookup: stat check before any hashing/parsing ----
    def get_file_row(self, path: str) -> Optional[FileRow]:
        # Normalized on both sides -- see read_lines() below for why.
        norm = path.replace("\\", "/")
        bs = "\\"
        with self._lock:
            row = self.conn.execute(
                "SELECT path, folder, size, mtime, content_hash, language, tier, content "
                "FROM files WHERE replace(path, ?, '/') = ?",
                (bs, norm),
            ).fetchone()
        return FileRow(*row) if row else None

    def upsert_file(self, row: FileRow):
        with self._lock:
            self.conn.execute(
                "INSERT INTO files (path, folder, size, mtime, content_hash, language, tier, content) "
                "VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT (path) DO UPDATE SET "
                "folder=excluded.folder, size=excluded.size, mtime=excluded.mtime, "
                "content_hash=excluded.content_hash, language=excluded.language, "
                "tier=excluded.tier, content=excluded.content",
                (row.path, row.folder, row.size, row.mtime, row.content_hash, row.language,
                 row.tier, row.content),
            )

    def touch_mtime(self, path: str, mtime: float):
        """Content unchanged (hash matched) but mtime moved — cheap update,
        no re-parse, no symbol rewrite."""
        with self._lock:
            self.conn.execute("UPDATE files SET mtime = ? WHERE path = ?", (mtime, path))

    # ---- symbols: replace-per-file (cheap, file is the unit of change) ----
    def replace_symbols_for_file(self, path: str, folder: str, symbols: list[dict]):
        with self._lock:
            self.conn.execute("DELETE FROM symbols WHERE file = ?", (path,))
            if symbols:
                self.conn.executemany(
                    "INSERT INTO symbols (name, file, folder, line, type) VALUES (?,?,?,?,?)",
                    [(s["name"], path, folder, s["line"], s["type"]) for s in symbols],
                )

    def symbols_in_folder(self, folder: str) -> list[Symbol]:
        # BUGFIX: this used to be an exact `folder = ?` match. On Windows,
        # `folder` is stored as index-time-computed, backslash-free now
        # (see indexer.py), but older DBs and the model's own forward-slash
        # guesses ("src/auth" vs a stored "src\auth") could still mismatch.
        # Normalizing both sides makes this tolerant of either style.
        norm = folder.replace("\\", "/")
        bs = "\\"
        with self._lock:
            rows = self.conn.execute(
                "SELECT name, file, folder, line, type FROM symbols "
                "WHERE replace(folder, ?, '/') = ? ORDER BY file, line",
                (bs, norm),
            ).fetchall()
        return [Symbol(*r) for r in rows]

    def find_definition(self, name: str) -> list[Symbol]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT name, file, folder, line, type FROM symbols WHERE name = ?",
                (name,),
            ).fetchall()
        return [Symbol(*r) for r in rows]

    # ---- skeleton: written once per folder at index time, read as-is ----
    def upsert_folder_skeleton(self, folder: str, file_count: int, symbol_count: int, folder_hash: str):
        with self._lock:
            self.conn.execute(
                "INSERT INTO folder_skeleton (folder, file_count, symbol_count, folder_hash, updated_at) "
                "VALUES (?,?,?,?,?) "
                "ON CONFLICT (folder) DO UPDATE SET "
                "file_count=excluded.file_count, symbol_count=excluded.symbol_count, "
                "folder_hash=excluded.folder_hash, updated_at=excluded.updated_at",
                (folder, file_count, symbol_count, folder_hash, time.time()),
            )

    def all_folder_skeletons(self) -> list[tuple]:
        with self._lock:
            return self.conn.execute(
                "SELECT folder, file_count, symbol_count FROM folder_skeleton ORDER BY folder"
            ).fetchall()

    def get_folder_hash(self, folder: str) -> Optional[str]:
        with self._lock:
            row = self.conn.execute(
                "SELECT folder_hash FROM folder_skeleton WHERE folder = ?", (folder,)
            ).fetchone()
        return row[0] if row else None

    # ---- grep: Tier 3 backstop. Scans stored raw text, not the index. ----
    def grep(self, pattern: str, limit: int = 50, regex: bool = True) -> list[tuple[str, int, str]]:
        """Line-by-line scan over every file that has stored content
        (any tier — Tier 1/2 files keep their content too, not just Tier
        3 raw ones). Falls back to a literal substring match if `pattern`
        doesn't compile as a regex, so a bad pattern degrades gracefully
        instead of raising. Returns (file, line_number, line_text) tuples,
        capped at `limit` total matches across all files."""
        import re as _re

        matcher = None
        if regex:
            try:
                matcher = _re.compile(pattern)
            except _re.error:
                matcher = None

        with self._lock:
            rows = self.conn.execute(
                "SELECT path, content FROM files WHERE content IS NOT NULL"
            ).fetchall()

        results: list[tuple[str, int, str]] = []
        for path, content in rows:
            if not content:
                continue
            for line_number, line_text in enumerate(content.splitlines(), start=1):
                hit = matcher.search(line_text) if matcher else (pattern in line_text)
                if hit:
                    results.append((path, line_number, line_text.strip()))
                    if len(results) >= limit:
                        return results
        return results

    # ---- find_callers: every usage site of a symbol, excluding its own
    # definition line(s). Deterministic word-boundary text scan over the
    # same stored content grep() uses — no call graph is built at index
    # time (tree-sitter here only extracts top-level definitions, not
    # call expressions), so this is intentionally a text-level match, not
    # a semantic one. Still exact/reproducible, matching the "no fuzzy
    # unless the question itself is fuzzy" rule the rest of retrieval follows.
    def find_callers(self, name: str, limit: int = 50) -> list[tuple[str, int, str]]:
        import re as _re

        pattern = _re.compile(r"\b" + _re.escape(name) + r"\b")
        with self._lock:
            def_locations = {
                (row[0], row[1])
                for row in self.conn.execute(
                    "SELECT file, line FROM symbols WHERE name = ?", (name,)
                ).fetchall()
            }
            rows = self.conn.execute(
                "SELECT path, content FROM files WHERE content IS NOT NULL"
            ).fetchall()

        results: list[tuple[str, int, str]] = []
        for path, content in rows:
            if not content:
                continue
            for line_number, line_text in enumerate(content.splitlines(), start=1):
                if (path, line_number) in def_locations:
                    continue  # skip the definition site itself
                if pattern.search(line_text):
                    results.append((path, line_number, line_text.strip()))
                    if len(results) >= limit:
                        return results
        return results

    # ---- read_lines: pull a raw line range from one file's stored text.
    # Reads from the same `content` column grep/find_callers scan, not
    # from disk — the indexed repo may not still be on disk by the time a
    # later question asks for it, but the stored content always is.
    def read_lines(self, path: str, start_line: int = 1,
                    end_line: Optional[int] = None) -> tuple[list[str], int]:
        """Returns (lines, total_line_count), 1-indexed inclusive range.
        Returns ([], 0) if the path isn't indexed or has no stored content
        — callers treat that as 'nothing to read', not an error to raise.

        BUGFIX: this used to be an exact `path = ?` match, which silently
        failed whenever the model's guessed path used a different slash
        style than what got stored (Windows' os.path.relpath() produced
        backslash paths; the model naturally writes forward slashes). That
        made read_file() return "no stored content" for files that WERE
        actually indexed, which is why the model would abandon the correct
        tool and fall back to guessing / searching unrelated documents.
        Normalizing both sides fixes the common case; if that still finds
        nothing, fall back to a suffix match (so "agent.py" or a partial
        path still resolves as long as it's unambiguous)."""
        norm = path.replace("\\", "/")
        bs = "\\"
        with self._lock:
            row = self.conn.execute(
                "SELECT content FROM files WHERE replace(path, ?, '/') = ?",
                (bs, norm),
            ).fetchone()
            if row is None:
                candidates = self.conn.execute(
                    "SELECT path, content FROM files "
                    "WHERE replace(path, ?, '/') LIKE ?",
                    (bs, "%/" + norm.lstrip("/")),
                ).fetchall()
                if len(candidates) == 1:
                    row = (candidates[0][1],)
        if row is None or row[0] is None:
            return [], 0
        all_lines = row[0].splitlines()
        total = len(all_lines)
        if total == 0:
            return [], 0
        if end_line is None:
            end_line = total
        start_idx = max(0, start_line - 1)
        end_idx = min(total, max(start_idx, end_line))
        return all_lines[start_idx:end_idx], total

    def clear_all(self):
        """Wipes every file/symbol/folder-skeleton row — mirrors
        DocStore.clear_all. Used by the 'Clear workspace' reset."""
        with self._lock:
            self.conn.execute("DELETE FROM files")
            self.conn.execute("DELETE FROM symbols")
            self.conn.execute("DELETE FROM folder_skeleton")

    def files_in_folder(self, folder: str) -> list[FileRow]:
        """Every indexed file (with stored content) whose folder is
        exactly `folder` — the code-side equivalent of DocStore's
        headings_for_doc, used by read_folder() to give the model a
        full-content overview of a small folder in one call instead of
        forcing it to guess exact file paths for read_file one at a
        time."""
        norm = folder.replace("\\", "/")
        bs = "\\"
        with self._lock:
            rows = self.conn.execute(
                "SELECT path, folder, size, mtime, content_hash, language, tier, content "
                "FROM files WHERE replace(folder, ?, '/') = ? ORDER BY path",
                (bs, norm),
            ).fetchall()
        return [FileRow(*r) for r in rows]

    # ---- health/status readout: how many files landed on each tier ----
    def tier_counts(self) -> list[tuple[Optional[str], int]]:
        with self._lock:
            return self.conn.execute(
                "SELECT tier, COUNT(*) FROM files GROUP BY tier ORDER BY tier"
            ).fetchall()

    def commit(self):
        with self._lock:
            self.conn.commit()

    def close(self):
        with self._lock:
            self.conn.close()
