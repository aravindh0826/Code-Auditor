"""
repo_map.py

Section 5's decided direction, implemented:
  - build_skeleton(): the always-resident piece. Reads the precomputed
    folder_skeleton table (written incrementally by indexer.py) — this is
    a SELECT, not a walk over every symbol. Cost is ~flat w.r.t. repo size.
  - expand_folder(store, path): the on-demand tool. Real symbol table for
    one folder, TOON-encoded with the path-dictionary lever (section 5's
    second lever) applied automatically since it's now free to do per-call.

This is the actual tool contract mentioned as open item #1 in the handoff.
"""

from __future__ import annotations
from storage import IndexStore
from toon import toon_table, toon_table_with_path_dict
import context_config as cfg


def build_skeleton(store: IndexStore) -> str:
    rows = [
        {"path": folder, "files": file_count, "symbols": symbol_count}
        for folder, file_count, symbol_count in store.all_folder_skeletons()
    ]
    return toon_table("folders", rows, ["path", "files", "symbols"])


def expand_folder(store: IndexStore, folder: str) -> str:
    """Tool contract:
        expand_folder(folder: str) -> TOON string
    Returns that folder's real symbol table only. Not called unless the
    current question actually touches that folder.
    """
    symbols = store.symbols_in_folder(folder)
    rows = [{"name": s.name, "line": s.line, "type": s.type, "file": s.file} for s in symbols]
    if not rows:
        return f"symbols[0]{{name,line,type,file}}:\n"
    return toon_table_with_path_dict(
        "symbols", rows, path_field="file", other_fields=["name", "line", "type"]
    )


def find_definition(store: IndexStore, name: str) -> str:
    """Second retrieval-tier tool from section 04 — exact symbol lookup,
    bypasses the repo map entirely."""
    symbols = store.find_definition(name)
    rows = [{"name": s.name, "file": s.file, "line": s.line, "type": s.type} for s in symbols]
    return toon_table("symbols", rows, ["name", "file", "line", "type"])


def grep_code(store: IndexStore, pattern: str, limit: int = 50) -> str:
    """Query-side half of the grep tool. agent.py calls this, never
    store.grep() directly, so the TOON-encoding convention (and the
    path-dictionary lever, same as expand_folder) stays consistent across
    every tool that returns file-scoped rows."""
    hits = store.grep(pattern, limit=limit)
    rows = [{"line": line, "text": text, "file": file} for file, line, text in hits]
    if not rows:
        return f"matches[0]{{file,line,text}}:\n"
    return toon_table_with_path_dict(
        "matches", rows, path_field="file", other_fields=["line", "text"]
    )


def find_callers(store: IndexStore, name: str, limit: int = 50) -> str:
    """Fourth Tier-1 tool from the pipeline reference — every usage site
    of a symbol, not just where it's defined. Query-side wrapper around
    store.find_callers(), same TOON/path-dictionary convention as grep_code."""
    hits = store.find_callers(name, limit=limit)
    rows = [{"line": line, "text": text, "file": file} for file, line, text in hits]
    if not rows:
        return f"callers[0]{{file,line,text}}:\n"
    return toon_table_with_path_dict(
        "callers", rows, path_field="file", other_fields=["line", "text"]
    )


def read_folder(store: IndexStore, folder: str) -> str:
    """Code-side equivalent of doc_map.py's read_document: full (capped)
    text content for up to READ_FOLDER_MAX_FILES files directly inside
    ONE folder, in a single call. Exists because expand_folder alone is
    frequently useless for a broad "explain this folder/what does this
    do" question — a folder of small scripts (hello.py, app.js, a config
    file) often has few or zero recognized symbols, so the symbol table
    is empty even though the files themselves have plenty of content.
    Without this, the model had to already know each exact file path to
    call read_file, which it usually doesn't have for a first broad
    question."""
    files = store.files_in_folder(folder)
    if not files:
        return (
            f"No indexed files found directly in folder {folder!r}. Check "
            "the exact folder path against the CODE skeleton, or call "
            "expand_folder first to confirm it exists."
        )

    take = files[: cfg.READ_FOLDER_MAX_FILES]
    remaining = files[cfg.READ_FOLDER_MAX_FILES :]

    rows = []
    for f in take:
        text = f.content or ""
        truncated = len(text) > cfg.READ_FOLDER_FILE_CHARS
        if truncated:
            text = text[: cfg.READ_FOLDER_FILE_CHARS]
            text += f" ...[truncated — use read_file(path={f.path!r}) for the rest]"
        rows.append({"file": f.path, "content": text})

    out = toon_table_with_path_dict(
        "files", rows, path_field="file", other_fields=["content"]
    )
    if remaining:
        names = ", ".join(f.path for f in remaining[:20])
        more = "..." if len(remaining) > 20 else ""
        out += (
            f"\n[NOTE: {len(remaining)} more file(s) in {folder!r} were NOT "
            f"included in this call ({names}{more}). Call read_file(path) "
            f"for any of those specifically.]"
        )
    return out


def read_file(store: IndexStore, path: str, start_line: int = 1,
               end_line: "int | None" = None) -> str:
    """Third Tier-1 tool from the pipeline reference — pull only the
    specific lines needed from ONE file, the code-side equivalent of
    doc_map.py's read_section. Reads from the same stored `content` grep
    already scans (not from disk), so this works even for a repo whose
    on-disk extraction directory no longer exists by the time a later
    question asks for it. Capped at READ_FILE_MAX_LINES per call, same
    "truncate with an explicit marker, never silently" rule as the rest
    of the tool layer."""
    lines, total = store.read_lines(path, start_line, end_line)
    if total == 0:
        return (
            f"error: no stored content for '{path}' — use the exact path "
            "from a previous grep/find_definition/find_callers/expand_folder "
            "result, not a guessed one."
        )

    max_lines = cfg.READ_FILE_MAX_LINES
    truncated = len(lines) > max_lines
    if truncated:
        lines = lines[:max_lines]

    shown_start = max(1, start_line)
    shown_end = shown_start + len(lines) - 1
    numbered = "\n".join(f"{shown_start + i}: {text}" for i, text in enumerate(lines))

    header = f"{path} (showing lines {shown_start}-{shown_end} of {total} total):\n"
    footer = ""
    if truncated:
        footer = (
            f"\n...[truncated at {max_lines} lines — call read_file again "
            f"with start_line={shown_end + 1} to continue]"
        )
    return header + numbered + footer
