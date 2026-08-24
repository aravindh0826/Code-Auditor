"""
context_config.py

Every number that controls how much text is allowed to reach the LLM
lives here. Nothing else in doc_map.py / agent.py should hardcode a
budget — import it from here so it's one place to tune, and one place
to look when something like "context limit reached, 19k tokens" happens
again.

All of these can be overridden with an environment variable of the same
name (prefixed CE_) without touching code, e.g.:

    setx CE_CONTEXT_TOKEN_BUDGET "4000"

Defaults are sized for a 200K-token-class model context window, with
room to spare for the system prompt + skeleton + the model's own
reasoning/answer. CONTEXT_TOKEN_BUDGET (~190K) is the ceiling actually
enforced on the running conversation; the model picked via NIM_MODEL
must itself support a context window at or above that (check the
model's listing on build.nvidia.com) or the provider will reject the
request — this file cannot make a small-context model larger, it only
stops the app from artificially truncating a model that already
supports 200K+.
"""

from __future__ import annotations
import os


def _int_env(name: str, default: int) -> int:
    val = os.environ.get(f"CE_{name}")
    if not val:
        return default
    try:
        return int(val)
    except ValueError:
        return default


# --- per-tool-call caps (applied at the source, in doc_map.py) -------------

# Max characters of raw extracted text returned for ONE section by
# read_section / read_document. A section longer than this gets cut with
# an explicit "...[truncated]" marker — never a silent cut. This alone is
# what stops one bloated section (a scanned chapter, a huge page dump)
# from single-handedly blowing the budget.
SECTION_TRUNCATE_CHARS = _int_env("SECTION_TRUNCATE_CHARS", 12000)

# read_document caps how many sections it will pack into ONE tool result.
# Past this, the model is told to use search()/read_section() to go
# deeper instead of pulling an entire book in one call.
READ_DOCUMENT_MAX_SECTIONS = _int_env("READ_DOCUMENT_MAX_SECTIONS", 40)

# search()/find_relevant() row cap and per-row snippet cap.
SEARCH_MAX_ROWS = _int_env("SEARCH_MAX_ROWS", 20)
SEARCH_SNIPPET_CHARS = _int_env("SEARCH_SNIPPET_CHARS", 400)

# read_file's cap on how many lines of ONE file get returned per call —
# same "truncate with an explicit marker, never silently" rule as
# SECTION_TRUNCATE_CHARS above, just line-based since code is read by
# line number (from grep/find_definition/find_callers results) rather
# than by section.
READ_FILE_MAX_LINES = _int_env("READ_FILE_MAX_LINES", 1500)

# read_folder caps how many files it will pack into ONE tool result, and
# how many characters of each file it includes — the code-side
# equivalent of READ_DOCUMENT_MAX_SECTIONS/SECTION_TRUNCATE_CHARS. This
# is what lets a broad "explain this folder" question about a handful of
# small code files (which often have zero functions/classes, so
# expand_folder's symbol table alone is useless) get answered from real
# file content in one call instead of the model guessing exact paths for
# read_file one at a time.
READ_FOLDER_MAX_FILES = _int_env("READ_FOLDER_MAX_FILES", 40)
READ_FOLDER_FILE_CHARS = _int_env("READ_FOLDER_FILE_CHARS", 8000)

# --- belt-and-suspenders cap (applied in agent.py, on EVERY tool result) ---

# However a tool result was built, it never gets appended to the
# conversation above this many tokens (chars/4 heuristic — see
# toon.count_tokens). Small individual caps above should make this rare;
# this exists so a bug in any one tool can't reintroduce the 19k-token
# problem.
TOOL_RESULT_MAX_TOKENS = _int_env("TOOL_RESULT_MAX_TOKENS", 20000)

# --- whole-conversation budget (applied in agent.py, before every round) ---

# Running total the agent tries to keep the WHOLE message list under
# (system prompt + skeleton + every tool result accumulated across
# rounds so far). A single broad question can trigger several tool
# rounds; without this, round 5 or 6 can quietly be sitting on top of
# 15-20k tokens of old tool output the model doesn't need anymore. Once
# a new round would push the running total over this, the oldest tool
# results get collapsed to a one-line placeholder — the system prompt,
# the original question, and the most recent round are always kept
# intact.
CONTEXT_TOKEN_BUDGET = _int_env("CONTEXT_TOKEN_BUDGET", 190000)

# How many of the most recent tool-call/tool-result rounds are always
# protected from collapsing, no matter the budget.
PROTECT_LAST_N_ROUNDS = _int_env("PROTECT_LAST_N_ROUNDS", 6)

# Max tokens the model is allowed to generate per completion call. Some
# OpenAI-compatible endpoints (NIM included) fall back to a small default
# completion length when max_tokens is omitted entirely -- enough for a
# terse tool-call request, not enough for an actual explanation, so a
# real answer could come back silently truncated (in the worst case, to
# nothing at all -- see agent.py's empty-completion handling). This is an
# explicit, generous cap instead of whatever the endpoint defaults to.
MAX_ANSWER_TOKENS = _int_env("MAX_ANSWER_TOKENS", 4096)

# Hard wall-clock ceiling (seconds) for one ask() call, across ALL rounds.
# MAX_TOOL_ROUNDS alone doesn't bound this: 8 rounds * a slow/rate-limited
# NIM endpoint (timeout=90s, max_retries=1 -> up to ~180s/round) can run for
# 20+ minutes with the GUI's send button disabled the whole time and no
# error shown — this stops that and returns a clear message instead.
MAX_TOTAL_SECONDS = _int_env("MAX_TOTAL_SECONDS", 320)

# --- indexing scope ------------------------------------------------------

# By default, doc_indexer.py ONLY indexes the 5 formats with a real
# extractor registered (.pdf, .md, .markdown, .docx, .txt) — this is the
# noise-reduction gate described in doc_indexer.py's own docstring.
# Everything else (.py, .js, .json, .yml, config/build/generated files,
# etc.) is left to the CODE pipeline (indexer.py) only.
#
# This used to default to "1" (index everything as paragraph-split
# plaintext), which silently double-indexed every source file: once
# properly via tree-sitter in the code pipeline, and once as garbage
# "documents" (one section per blank-line-separated paragraph, titled by
# whatever the first line happened to be). That put source files like
# ait\visualize_3d.py into the DOCUMENT skeleton alongside real docs, so
# a question like "what does visualize_3d.py do" could get answered via
# expand_document/read_section — fragments of code with no real
# structure — instead of the code tools (expand_folder/read_file) that
# actually understand it. Set CE_INDEX_ALL_AS_TEXT=1 to restore the old
# "index anything decodable as text" behavior if you actually want that.
INDEX_ALL_AS_TEXT = os.environ.get("CE_INDEX_ALL_AS_TEXT", "0") == "1"

# --- real compiler backend (find_errors, non-Python languages) -----------

# Docker image built from docker/compiler/Dockerfile — contains gcc, g++,
# javac, go, rustc, node/tsc for real compile/syntax checks (not model
# guessing). Built by scripts/build_compiler_image.sh or docker-compose.
COMPILER_IMAGE = os.environ.get("CE_COMPILER_IMAGE", "context-engine-compiler:latest")

# Hard wall-clock ceiling (seconds) for one `docker run` compile/lint
# invocation. Untrusted source is executed inside the container's build
# tools (compilers, not the source itself) with --network none and a
# memory cap — see compiler_service.py — but a pathological input (e.g.
# a C file that makes gcc's preprocessor loop) still needs a hard stop.
COMPILER_TIMEOUT_SECONDS = _int_env("COMPILER_TIMEOUT_SECONDS", 30)
