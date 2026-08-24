"""
lint_tool.py

NEW, ADDITIVE FEATURE — does not change any existing tool, file, or
behavior. This is the piece that was actually missing for "find the bugs
in my code": every existing tool (grep, read_file, find_definition, ...)
only ever *retrieves* text — none of them *check* anything. The model was
being asked to spot bugs by eyeballing whatever text it happened to
retrieve, with no deterministic line-numbered ground truth to work from.
That's exactly why "detect errors in the codebase and pinpoint it" wasn't
working: there was nothing checking the code, only a language model
reading it and guessing.

`lint_file()` below runs REAL, deterministic static analysis and returns
exact (line, message) findings — not a guess, an actual answer a tool
computed. Two layers, in order, matching how a human would triage:

  1. ast.parse() — catches SyntaxError. If the file doesn't even parse,
     nothing past that point is checkable, so this is reported alone.
  2. pyflakes — a fast, dependency-free, pure static-analysis linter (no
     network calls, no code execution, nothing the file itself can
     influence) that catches real semantic bugs a parser alone can't:
     undefined names, unused imports, unused local variables, redefined
     functions, etc.

Scope, honestly stated: the deep two-layer Python check covers .py files.
For every other language, `lint_file()` dispatches to compiler_service.py,
which runs the REAL compiler/toolchain for that language (gcc, g++,
javac, go, rustc, tsc, php, ruby) inside an isolated Docker container —
actual compiler diagnostics, not a model guessing. If Docker isn't
available or the extension has no compiler wired up, it says so plainly
rather than silently doing nothing.

Source is read from the LIVE file on disk first (see _resolve_source),
not from what happened to be indexed at upload time — a file can change
after indexing, and bug-finding should check the file as it is now.
"""

from __future__ import annotations
import ast
import difflib
import os

from storage import IndexStore
from toon import toon_table
import compiler_service

UPLOAD_ROOT = os.path.join(os.path.dirname(__file__), "uploaded_docs")


def _resolve_source(store: IndexStore, path: str) -> tuple[str | None, str]:
    """Bug finding must check the file itself, not a stale copy — this
    reads the LIVE file on disk first (the same file the user actually
    uploaded/edited, at UPLOAD_ROOT/<indexed relative path>) and only
    falls back to the indexed `content` column if the file is no longer
    on disk (e.g. the workspace was cleared after indexing). Returns
    (source_or_None, origin) where origin is 'disk' or 'index' so callers
    can tell the model honestly which one was actually checked."""
    abs_path = os.path.normpath(os.path.join(UPLOAD_ROOT, path.replace("\\", "/").lstrip("/")))
    root_norm = os.path.normpath(UPLOAD_ROOT)
    if os.path.commonpath([abs_path, root_norm]) == root_norm and os.path.isfile(abs_path):
        try:
            with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read(), "disk"
        except OSError:
            pass
    row = store.get_file_row(path)
    if row is not None and row.content is not None:
        return row.content, "index"
    return None, "none"


def _collect_bound_names(tree: ast.AST) -> set[str]:
    """Every name this file actually binds somewhere: function/class
    names, parameters, assignment targets, imported names. Used only to
    suggest likely-intended names for an UndefinedName finding (typo
    detection) — this is NOT scope-aware (doesn't check whether a name is
    actually in scope at the flagged line), it's a same-file "did you mean
    one of these" hint, which is exactly the level of confidence a
    suggestion, not an auto-fix, should carry."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.split(".")[0])
    return names


def _run_pyflakes(source: str, path: str) -> list[dict]:
    """Returns [{"line": int, "type": str, "message": str, "code": str}, ...]
    for every semantic issue pyflakes finds (undefined names, unused
    imports, unused variables, redefinitions, etc). Caller has already
    confirmed `source` parses (ast.parse succeeded), so this only runs on
    syntactically valid code — pyflakes needs a valid AST to check.
    `code` is the actual source text of the flagged line, included so a
    caller (the model, ultimately) can quote real code and propose a
    real fix instead of describing the bug in the abstract.

    Two finding types get an extra, deterministic hint appended to
    `message` here (computed once, by code, not left for the model to
    infer and possibly get backwards):
      - UndefinedName: a same-file "did you mean X?" suggestion via
        difflib, when a similarly-spelled bound name exists — this is
        almost always a typo, and naming the likely intended name turns
        a vague "define this before use" answer into a specific,
        actionable one.
      - RedefinedWhileUnused: pyflakes' own message ("redefinition of
        unused X from line Y") doesn't say which definition actually
        runs, which is easy to get backwards — the LATER definition
        (this finding's line) is the one that executes; the EARLIER one
        (line Y) is the dead, unreachable one. Spelled out explicitly so
        a fix suggestion can't point at the wrong one.
    """
    try:
        from pyflakes.api import check as _pyflakes_available  # noqa: F401
        from pyflakes.checker import Checker
    except ImportError:
        return [{
            "line": 0, "type": "setup",
            "message": (
                "pyflakes isn't installed, so only the syntax check ran "
                "(see above/below). Run: pip install pyflakes"
            ),
            "code": "",
        }]

    tree = ast.parse(source, filename=path)
    checker = Checker(tree, filename=path)
    source_lines = source.splitlines()
    bound_names = _collect_bound_names(tree)

    findings = []
    for msg in sorted(checker.messages, key=lambda m: m.lineno):
        type_name = type(msg).__name__
        text = msg.message % msg.message_args
        line_text = source_lines[msg.lineno - 1].strip() if 0 < msg.lineno <= len(source_lines) else ""

        if type_name == "UndefinedName" and msg.message_args:
            bad_name = msg.message_args[0]
            close = difflib.get_close_matches(
                bad_name, sorted(bound_names - {bad_name}), n=2, cutoff=0.6
            )
            if close:
                text += (
                    f" — likely a typo: this file already defines "
                    f"{', '.join(repr(c) for c in close)}, which {'is' if len(close) == 1 else 'are'} "
                    f"very close to {bad_name!r}. The fix is almost "
                    f"certainly renaming {bad_name!r} to the matching "
                    "name here, not defining a new variable."
                )
        elif type_name == "RedefinedWhileUnused" and len(msg.message_args) >= 2:
            redefined_name, orig_line = msg.message_args[0], msg.message_args[1]
            text += (
                f" — the definition at line {msg.lineno} (this one) is "
                f"the one that actually runs; the earlier definition at "
                f"line {orig_line} is dead code, permanently shadowed and "
                f"unreachable. If this is a fix, remove or rename the "
                f"EARLIER definition (line {orig_line}), not this one."
            )

        findings.append({
            "line": msg.lineno,
            "type": type_name,
            "message": text,
            "code": line_text,
        })
    return findings


def lint_file(store: IndexStore, path: str) -> str:
    """Tool contract: lint_file(path: str) -> TOON-ish string.
    Reads the file itself (live, on disk, when it's still there — see
    _resolve_source) and runs REAL checks against it: ast+pyflakes for
    Python, the actual compiler/toolchain (via Docker, compiler_service.py)
    for every other supported language. Returns exact line numbers for
    every finding, or an explicit 'no errors found' — never a guess."""
    source, origin = _resolve_source(store, path)
    if source is None:
        return (
            f"error: no content available for '{path}' — not found on "
            "disk under uploaded_docs/ and not in the index either. Use "
            "the exact path from a previous grep/find_definition/"
            "expand_folder/read_folder result, not a guessed one."
        )
    origin_note = (
        "checked the live uploaded file" if origin == "disk"
        else "the on-disk file was gone, so this checked the indexed copy "
             "from when it was last uploaded — it may be stale"
    )

    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext != "py":
        result = compiler_service.compile_check(path, source)
        return f"[{origin_note}]\n" + result

    # Layer 1: does it even parse?
    try:
        ast.parse(source, filename=path)
    except SyntaxError as e:
        rows = [{
            "line": e.lineno or 0,
            "type": "SyntaxError",
            "message": str(e.msg),
            "code": (e.text or "").strip(),
        }]
        out = toon_table("findings", rows, ["line", "type", "message", "code"])
        return (
            f"[{origin_note}]\n" + out
            + f"\n[{path} does not parse — this is a hard error, the file "
            "cannot run at all until this is fixed. No further checks "
            "(pyflakes) were run, since they require a valid parse tree.]"
        )

    # Layer 2: real semantic checks now that we know it parses.
    findings = _run_pyflakes(source, path)
    if not findings:
        return (
            f"[{origin_note}]\n"
            f"No errors found in {path} by static analysis (syntax check "
            "+ pyflakes semantic check: undefined names, unused imports, "
            "unused variables, redefinitions). This does not guarantee "
            "the code is bug-free — static analysis catches a specific, "
            "real class of issues, not logic errors, off-by-one bugs, "
            "wrong business logic, etc. Say so plainly if the user asks "
            "about those; don't imply this check covers more than it does."
        )
    rows = findings
    return f"[{origin_note}]\n" + toon_table("findings", rows, ["line", "type", "message", "code"])
