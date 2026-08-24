"""
regex_fallback.py

Tier 2 of the indexing chain (see indexer.py's module docstring for the
full 1->2->3 picture). Text-pattern symbol extraction for use when a file
either has no tree-sitter grammar registered at all, or Tier 1 raised on
a malformed file.

Deliberately NOT built on top of indexer.py's TOP_LEVEL_KINDS_BY_LANGUAGE.
Those are AST *node type* names (e.g. "function_definition") that only
mean something to a tree-sitter parse tree; conflating them with regex
patterns over raw text would be a category error — a regex here matches
literal source syntax (keywords, braces, indentation), not a grammar
production. The two tables happen to describe the same real-world
concepts (functions, classes, structs...) but are independent artifacts
that must be maintained separately.

Every family's patterns are intentionally permissive (favor recall over
precision) since a false positive here just means one extra symbol row
that a real parser would have filtered; a false negative means a symbol
silently doesn't exist anywhere in the index, which is the worse failure
for a code-search tool.

Public contract:
    family_for_ext(ext) -> Optional[str]
    extract_symbols_regex(family, text, rel_path) -> list[dict]

The returned dicts are shaped exactly like tree-sitter's
`_parse_symbols()` output ({"name","file","line","type"}) so callers
(indexer.py) never need to branch on which tier actually produced a
given symbol.
"""

from __future__ import annotations
import re

# Extensions with no tree-sitter grammar anywhere in this project, mapped
# straight to a family. (Languages that DO have a tree-sitter grammar use
# their tree-sitter language name as the family — see FAMILY_PATTERNS
# keys below, which line up with indexer.LANGUAGE_BY_EXT's values.)
EXT_TO_FAMILY = {
    ".scala": "scala",
    ".m": "objc",
    ".mm": "objc",
}


def family_for_ext(ext: str) -> "str | None":
    """Returns the regex family for a given extension, or None if there
    is no Tier 2 coverage for it either. Checks the extras map first,
    then falls back to treating the extension's tree-sitter language name
    (if any) as the family name directly — those two namespaces share
    Python/C/etc family names on purpose so a single FAMILY_PATTERNS
    table covers both "has tree-sitter but it failed" and "never had
    tree-sitter" cases."""
    if ext in EXT_TO_FAMILY:
        return EXT_TO_FAMILY[ext]
    # Lazy import to avoid a circular import (indexer.py imports this module).
    from indexer import LANGUAGE_BY_EXT
    return LANGUAGE_BY_EXT.get(ext)


# Each family maps to a list of (compiled_pattern, kind, name_group).
# name_group is always 1: every pattern's first capture group is the
# identifier. Patterns are anchored loosely (line-based, MULTILINE) since
# we're scanning raw text, not a tree.
_FAMILY_PATTERNS: dict[str, list[tuple[re.Pattern, str]]] = {
    "python": [
        (re.compile(r"^\s*def\s+(\w+)\s*\(", re.MULTILINE), "function"),
        (re.compile(r"^\s*class\s+(\w+)\s*[:(]", re.MULTILINE), "class"),
    ],
    "c": [
        (re.compile(r"^\s*(?:static\s+|inline\s+)*[\w\*]+\s+\**(\w+)\s*\([^;{]*\)\s*\{", re.MULTILINE), "function"),
        (re.compile(r"^\s*struct\s+(\w+)\s*\{", re.MULTILINE), "struct"),
        (re.compile(r"^\s*enum\s+(\w+)\s*\{", re.MULTILINE), "enum"),
    ],
    "cpp": [
        (re.compile(r"^\s*(?:static\s+|inline\s+|virtual\s+)*[\w:<>\*&]+\s+\**(\w+)\s*\([^;{]*\)\s*(?:const\s*)?\{", re.MULTILINE), "function"),
        (re.compile(r"^\s*class\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*struct\s+(\w+)", re.MULTILINE), "struct"),
    ],
    "java": [
        (re.compile(r"^\s*(?:public|private|protected|static|final|abstract|synchronized|\s)*[\w<>\[\],\s]+?\s(\w+)\s*\([^;{]*\)\s*(?:throws\s+[\w,\s]+)?\{", re.MULTILINE), "function"),
        (re.compile(r"^\s*(?:public|private|protected|\s)*class\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*(?:public|private|protected|\s)*interface\s+(\w+)", re.MULTILINE), "interface"),
    ],
    "c_sharp": [
        (re.compile(r"^\s*(?:public|private|protected|internal|static|virtual|override|async|\s)*[\w<>\[\],\s]+?\s(\w+)\s*\([^;{]*\)\s*\{", re.MULTILINE), "function"),
        (re.compile(r"^\s*(?:public|private|protected|internal|\s)*class\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*(?:public|private|protected|internal|\s)*interface\s+(\w+)", re.MULTILINE), "interface"),
    ],
    "javascript": [
        (re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s*\*?\s+(\w+)\s*\(", re.MULTILINE), "function"),
        (re.compile(r"^\s*(?:export\s+)?class\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>", re.MULTILINE), "function"),
        (re.compile(r"^\s*(\w+)\s*\([^;{]*\)\s*\{", re.MULTILINE), "function"),
    ],
    "typescript": [
        (re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s*\*?\s+(\w+)\s*[<(]", re.MULTILINE), "function"),
        (re.compile(r"^\s*(?:export\s+)?class\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*(?:export\s+)?interface\s+(\w+)", re.MULTILINE), "interface"),
        (re.compile(r"^\s*(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>", re.MULTILINE), "function"),
    ],
    "php": [
        (re.compile(r"^\s*(?:public\s+|private\s+|protected\s+|static\s+)*function\s+&?(\w+)\s*\(", re.MULTILINE), "function"),
        (re.compile(r"^\s*class\s+(\w+)", re.MULTILINE), "class"),
    ],
    "ruby": [
        (re.compile(r"^\s*def\s+(?:self\.)?(\w+[?!=]?)", re.MULTILINE), "function"),
        (re.compile(r"^\s*class\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*module\s+(\w+)", re.MULTILINE), "module"),
    ],
    "go": [
        (re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?(\w+)\s*\(", re.MULTILINE), "function"),
        (re.compile(r"^\s*type\s+(\w+)\s+(?:struct|interface)\s*\{", re.MULTILINE), "type"),
    ],
    "rust": [
        (re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)", re.MULTILINE), "function"),
        (re.compile(r"^\s*(?:pub\s+)?struct\s+(\w+)", re.MULTILINE), "struct"),
        (re.compile(r"^\s*(?:pub\s+)?enum\s+(\w+)", re.MULTILINE), "enum"),
        (re.compile(r"^\s*(?:pub\s+)?trait\s+(\w+)", re.MULTILINE), "trait"),
        (re.compile(r"^\s*impl(?:<[^>]*>)?\s+(?:\w+\s+for\s+)?(\w+)", re.MULTILINE), "impl"),
    ],
    "swift": [
        (re.compile(r"^\s*(?:public\s+|private\s+|internal\s+|fileprivate\s+|open\s+)*func\s+(\w+)", re.MULTILINE), "function"),
        (re.compile(r"^\s*(?:public\s+|private\s+|internal\s+|open\s+)*class\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*(?:public\s+|private\s+|internal\s+|open\s+)*protocol\s+(\w+)", re.MULTILINE), "protocol"),
    ],
    "kotlin": [
        (re.compile(r"^\s*(?:public\s+|private\s+|internal\s+|protected\s+)*fun\s+(\w+)", re.MULTILINE), "function"),
        (re.compile(r"^\s*(?:public\s+|private\s+|internal\s+|protected\s+)*class\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*(?:public\s+|private\s+|internal\s+|protected\s+)*object\s+(\w+)", re.MULTILINE), "object"),
    ],
    "bash": [
        (re.compile(r"^\s*(?:function\s+)?(\w+)\s*\(\)\s*\{", re.MULTILINE), "function"),
    ],
    "scala": [
        (re.compile(r"^\s*def\s+(\w+)", re.MULTILINE), "function"),
        (re.compile(r"^\s*class\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*object\s+(\w+)", re.MULTILINE), "object"),
        (re.compile(r"^\s*trait\s+(\w+)", re.MULTILINE), "trait"),
    ],
    "objc": [
        (re.compile(r"^\s*[-+]\s*\([\w\s\*]+\)\s*(\w+)", re.MULTILINE), "function"),
        (re.compile(r"^\s*@interface\s+(\w+)", re.MULTILINE), "class"),
        (re.compile(r"^\s*@implementation\s+(\w+)", re.MULTILINE), "class"),
    ],
}


def extract_symbols_regex(family: "str | None", text: str, rel_path: str) -> list[dict]:
    """Returns [] (never raises) if `family` has no pattern table or the
    text is empty — callers treat an empty result as "Tier 2 found
    nothing" and fall through to Tier 3, not as an error."""
    if not family or family not in _FAMILY_PATTERNS or not text:
        return []

    symbols: list[dict] = []
    for pattern, kind in _FAMILY_PATTERNS[family]:
        for m in pattern.finditer(text):
            name = m.group(1)
            if not name:
                continue
            line = text.count("\n", 0, m.start()) + 1
            symbols.append({"name": name, "file": rel_path, "line": line, "type": kind})
    return symbols
