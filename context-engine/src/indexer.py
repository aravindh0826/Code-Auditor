"""
indexer.py

Stage 03 (Indexing) from the handoff, with the fast-path fix applied:

  OLD assumption (section 2): "recompute hashes, skip re-parsing any
  subtree whose hash matches" — but computing a hash still means reading
  every file's full content on every run.

  FIX applied here: check (size, mtime) against the stored row FIRST.
  Only read+hash the file if either changed. Only re-parse if the hash
  changed too (a touch with no content change still skips parsing).
  This is what makes a re-scan of an unchanged repo actually cheap instead
  of just "cheap after the expensive part."

Three-level short-circuit per file, cheapest first:
  1. size+mtime match stored row      -> skip entirely (no read, no hash)
  2. hash matches stored row          -> update mtime only, skip parse
  3. hash found in global symbol cache -> skip parsing, reuse cached symbols
                                          (only for vendored/generated files —
                                          see cache.is_cacheable)
  4. otherwise                        -> actually parse with tree-sitter

Folder hash (Merkle-style rollup) is still computed for reporting /
change-detection at the folder level, but it's a rollup of per-file hashes
already computed in step 2-3 above — it's not an extra read.
"""

from __future__ import annotations
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from storage import IndexStore, FileRow
from cache import SymbolCache, is_cacheable
from regex_fallback import family_for_ext, extract_symbols_regex

SKIP_DIRS = {"__pycache__", ".git", "venv", ".venv", "node_modules", ".mypy_cache"}

# Per-file cap on stored text (used for grep/Tier 3) so a huge generated
# or vendored file doesn't bloat the DB — grep still works on the first
# GREP_CONTENT_MAX_CHARS of it, which is enough for realistic searches.
GREP_CONTENT_MAX_CHARS = 200_000

# Genuine binaries: never treated as text even if they slip past the
# language/family gates below (e.g. a .so or .png with no extension match
# would otherwise fall all the way through to "store raw content").
_SKIP_CONTENT_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".svg",
    ".pdf", ".zip", ".tar", ".gz", ".7z", ".rar", ".exe", ".dll", ".so",
    ".dylib", ".bin", ".pyc", ".class", ".o", ".a", ".jar", ".woff",
    ".woff2", ".ttf", ".eot", ".mp3", ".mp4", ".mov", ".avi", ".db",
    ".bson",
}

LANGUAGE_BY_EXT = {
    ".py": "python",
    ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp",
    ".java": "java",
    ".cs": "c_sharp",
    ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".php": "php",
    ".rb": "ruby",
    ".go": "go",
    ".rs": "rust",
    ".swift": "swift",
    ".kt": "kotlin",
    ".sh": "bash",
}


_GRAMMAR_LOADERS = {
    "python":     lambda: __import__("tree_sitter_python").language(),
    "c":          lambda: __import__("tree_sitter_c").language(),
    "cpp":        lambda: __import__("tree_sitter_cpp").language(),
    "java":       lambda: __import__("tree_sitter_java").language(),
    "c_sharp":    lambda: __import__("tree_sitter_c_sharp").language(),
    "javascript": lambda: __import__("tree_sitter_javascript").language(),
    "typescript": lambda: __import__("tree_sitter_typescript").language_typescript(),
    "php":        lambda: __import__("tree_sitter_php").language_php(),
    "ruby":       lambda: __import__("tree_sitter_ruby").language(),
    "go":         lambda: __import__("tree_sitter_go").language(),
    "rust":       lambda: __import__("tree_sitter_rust").language(),
    "swift":      lambda: __import__("tree_sitter_swift").language(),
    "kotlin":     lambda: __import__("tree_sitter_kotlin").language(),
    "bash":       lambda: __import__("tree_sitter_bash").language(),
}

def _get_parser(language: str):
    if language not in _PARSER_CACHE:
        loader = _GRAMMAR_LOADERS.get(language)
        if loader is None:
            raise ValueError(f"no grammar registered for {language}")
        from tree_sitter import Language, Parser
        _PARSER_CACHE[language] = Parser(Language(loader()))
    return _PARSER_CACHE[language]

_PARSER_CACHE: dict = {}

TOP_LEVEL_KINDS_BY_LANGUAGE = {
    "python":     {"function_definition": "function", "class_definition": "class"},
    "c":          {"function_definition": "function", "struct_specifier": "struct", "enum_specifier": "enum"},
    "cpp":        {"function_definition": "function", "class_specifier": "class", "struct_specifier": "struct"},
    "java":       {"method_declaration": "function", "class_declaration": "class", "interface_declaration": "interface"},
    "c_sharp":    {"method_declaration": "function", "class_declaration": "class", "interface_declaration": "interface"},
    "javascript": {"function_declaration": "function", "class_declaration": "class", "method_definition": "function"},
    "typescript": {"function_declaration": "function", "class_declaration": "class", "method_definition": "function", "interface_declaration": "interface"},
    "php":        {"function_definition": "function", "class_declaration": "class", "method_declaration": "function"},
    "ruby":       {"method": "function", "class": "class", "module": "module"},
    "go":         {"function_declaration": "function", "method_declaration": "function", "type_spec": "type"},
    "rust":       {"function_item": "function", "struct_item": "struct", "enum_item": "enum", "trait_item": "trait", "impl_item": "impl"},
    "swift":      {"function_declaration": "function", "class_declaration": "class", "protocol_declaration": "protocol"},
    "kotlin":     {"function_declaration": "function", "class_declaration": "class", "object_declaration": "object"},
    "bash":       {"function_definition": "function"},
}


# C/C++'s function_definition node has no "name" field of its own — the
# identifier is nested inside its "declarator" field, and can be nested
# again under pointer/array/parenthesized declarators (e.g. `int *f(...)`
# or `int (*f)(...)`). Descend until an "identifier" node turns up.
def _c_like_function_name(node) -> str | None:
    declarator = node.child_by_field_name("declarator")
    while declarator is not None:
        if declarator.type == "identifier":
            return declarator.text.decode("utf-8")
        declarator = declarator.child_by_field_name("declarator")
    return None


def _parse_symbols(language: str, source: bytes, rel_path: str) -> list[dict]:
    parser = _get_parser(language)
    tree = parser.parse(source)
    kinds = TOP_LEVEL_KINDS_BY_LANGUAGE.get(language, {})
    symbols: list[dict] = []

    def walk(node):
        # Grammars reuse the same type string for a real syntax node AND
        # for a literal keyword/punctuation token in that node's own
        # children (e.g. Ruby's class-declaration node and the literal
        # "class" keyword token inside it are BOTH typed "class"). Only
        # named (grammar) nodes are real declarations — is_named=False
        # nodes are keyword/punctuation leaves and must be skipped, or
        # every declaration gets counted twice, once for real and once
        # as a nameless phantom.
        if node.is_named:
            kind = kinds.get(node.type)
            if kind is not None:
                if language in ("c", "cpp") and node.type == "function_definition":
                    name = _c_like_function_name(node) or "<anon>"
                else:
                    name_node = node.child_by_field_name("name")
                    name = name_node.text.decode("utf-8") if name_node else "<anon>"
                symbols.append({
                    "name": name, "file": rel_path,
                    "line": node.start_point[0] + 1, "type": kind,
                })
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return symbols


@dataclass
class IndexStats:
    files_seen: int = 0
    files_skipped_stat: int = 0     # size+mtime matched -> zero I/O
    files_skipped_hash: int = 0     # touched but content unchanged -> no reparse
    files_from_cache: int = 0       # global content-addressed cache hit
    files_parsed: int = 0           # actually ran tree-sitter (Tier 1)
    files_via_regex_fallback: int = 0  # Tier 2: no grammar, or Tier 1 failed
    files_via_raw_fallback: int = 0    # Tier 3: stored for grep only, no symbols
    folders_touched: int = 0
    elapsed_seconds: float = 0.0


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index_repo(root_dir: str, store: IndexStore, cache: SymbolCache) -> IndexStats:
    stats = IndexStats()
    t0 = time.time()

    # Pass 1 (sequential, cheap): walk + stat check. Decides who needs
    # actual work. This is the part that must be fast on every run.
    to_parse: list[tuple[str, str, str]] = []  # (full_path, rel_path, folder)
    changed_folders: set[str] = set()
    folder_files: dict[str, list[str]] = {}

    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            ext = os.path.splitext(fn)[1]
            language = LANGUAGE_BY_EXT.get(ext)
            if language is None and ext in _SKIP_CONTENT_EXTS:
                continue  # genuine binary -- never worth storing as text
            # BUGFIX: this used to also `continue` (dropping the file
            # entirely -- not parsed, not stored, not greppable) whenever
            # there was no tree-sitter grammar AND no regex family for its
            # extension. That silently threw away every .json/.yaml/.sql/
            # .html/.ps1/.tsv/etc. file, contradicting this module's own
            # Tier-3 promise a few lines down ("never fails -- file is
            # still stored with its text so grep() can find it"). Missing
            # symbol-extraction support just means Tier 1/2 come up empty;
            # it does not mean "skip the file."
            full = os.path.join(dirpath, fn)
            # BUGFIX: os.path.relpath() returns backslash-separated paths on
            # Windows (e.g. "ait\agent.py"), which then got stored verbatim
            # in the `path`/`folder` columns. The model naturally writes
            # paths with forward slashes when calling read_file/expand_folder
            # (e.g. "ait/agent.py") -- storage.py's lookups did an EXACT
            # string match, so every such call silently failed to find a
            # file that WAS actually indexed. That's why read_file/
            # expand_folder looked like they "found nothing," and why the
            # model fell back to guessing/hallucinating from unrelated
            # documents instead. Normalizing to "/" here (os.path.dirname
            # handles "/" fine on Windows) makes the stored path match what
            # the model actually writes.
            rel = os.path.relpath(full, root_dir).replace("\\", "/")
            folder = os.path.dirname(rel) or "."
            folder_files.setdefault(folder, []).append(rel)
            stats.files_seen += 1

            st = os.stat(full)
            stored = store.get_file_row(rel)

            if stored and stored.size == st.st_size and stored.mtime == st.st_mtime:
                # Level 1: nothing changed at all. Zero reads.
                continue

            with open(full, "rb") as f:
                content = f.read()
            content_hash = _hash_bytes(content)

            if stored and stored.content_hash == content_hash:
                # Level 2: mtime moved (e.g. touch/checkout) but bytes are
                # identical. Update mtime, skip parsing entirely.
                store.touch_mtime(rel, st.st_mtime)
                stats.files_skipped_hash += 1
                continue

            changed_folders.add(folder)
            to_parse.append((full, rel, folder, content, content_hash, language, st))

    # Pass 2 (parallel where it counts): only files that actually changed
    # get parsed. Grouped by language so each thread reuses one warm parser.
    def work(item):
        full, rel, folder, content, content_hash, language, st = item
        ext = os.path.splitext(rel)[1]
        family = language if language is not None else family_for_ext(ext)

        cached = cache.get(f"code:{content_hash}") if is_cacheable(rel) else None
        if cached is not None:
            symbols = [{**s, "line": int(s["line"])} for s in cached]
            try:
                cached_text = content.decode("utf-8", errors="replace")
            except Exception:
                cached_text = ""
            return (rel, folder, st, content_hash, language, symbols, True, "cache",
                    cached_text[:GREP_CONTENT_MAX_CHARS])

        # Content is decoded and stored regardless of which tier ends up
        # producing symbols — grep (Tier 3, conceptually) is a backstop
        # over EVERY file's raw text, not just the ones that fell all the
        # way through with zero symbols. A file that parsed cleanly under
        # tree-sitter should still be greppable for a literal string/error
        # message that isn't itself a symbol name.
        try:
            text = content.decode("utf-8", errors="replace")
        except Exception:
            text = ""

        symbols: list[dict] = []
        tier = None

        # Tier 1: tree-sitter, only if a real grammar is registered.
        # Wrapped so a parse failure on one malformed file degrades to
        # Tier 2 instead of crashing the whole index_repo() run.
        if language is not None:
            try:
                symbols = _parse_symbols(language, content, rel)
                if symbols:
                    tier = "tree_sitter"
            except Exception:
                symbols = []

        # Tier 2: regex fallback — either no tree-sitter grammar existed
        # at all, or Tier 1 ran but found/produced nothing (parse error,
        # or a genuinely symbol-less file).
        if not symbols:
            symbols = extract_symbols_regex(family, text, rel)
            if symbols:
                tier = "regex"

        # Tier 3: raw fallback. Never fails — if we still have zero
        # symbols, the file is still stored with its text (capped) so
        # grep() can find it, even though there's nothing in `symbols`.
        if tier is None:
            tier = "raw"

        if is_cacheable(rel) and tier in ("tree_sitter", "regex"):
            cache.put(f"code:{content_hash}", symbols, "symbols", ["name", "file", "line", "type"])

        stored_text = (text or "")[:GREP_CONTENT_MAX_CHARS]
        return rel, folder, st, content_hash, language, symbols, False, tier, stored_text

    by_language: dict[str, list] = {}
    for item in to_parse:
        full, rel, folder, content, content_hash, language, st = item
        ext = os.path.splitext(rel)[1]
        key = language or family_for_ext(ext) or "misc"
        by_language.setdefault(key, []).append(item)

    results = []
    with ThreadPoolExecutor(max_workers=max(1, len(by_language) or 1)) as pool:
        for language, items in by_language.items():
            results.extend(pool.map(work, items))

    for r in results:
        rel, folder, st, content_hash, language, symbols, from_cache, tier, stored_text = r

        store.upsert_file(FileRow(rel, folder, st.st_size, st.st_mtime, content_hash, language,
                                   tier=tier, content=stored_text))
        store.replace_symbols_for_file(rel, folder, symbols)
        if from_cache:
            stats.files_from_cache += 1
        elif tier == "tree_sitter":
            stats.files_parsed += 1
        elif tier == "regex":
            stats.files_via_regex_fallback += 1
        elif tier == "raw":
            stats.files_via_raw_fallback += 1

    # Pass 3 (sequential, cheap): rewrite the skeleton row for exactly the
    # folders that changed. This is what makes expand_folder / skeleton
    # reads a plain SELECT — the rollup is already sitting in storage.
    for folder in changed_folders:
        symbols = store.symbols_in_folder(folder)
        files_in_folder = sorted(set(s.file for s in symbols)) or folder_files.get(folder, [])
        folder_hash = _hash_bytes(
            "|".join(sorted(f"{s.file}:{s.name}:{s.line}" for s in symbols)).encode()
        )
        store.upsert_folder_skeleton(
            folder=folder,
            file_count=len(set(folder_files.get(folder, []))),
            symbol_count=len(symbols),
            folder_hash=folder_hash,
        )
    store.commit()

    stats.files_skipped_stat = stats.files_seen - len(to_parse) - stats.files_skipped_hash
    stats.folders_touched = len(changed_folders)
    stats.elapsed_seconds = time.time() - t0
    return stats
