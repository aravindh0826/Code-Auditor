"""
agent.py

The agentic loop: skeleton lives permanently in the system prompt (~one
line per document, no bodies), and the model calls tools to pull in
exactly the section(s) it needs, on demand.

WHAT CHANGED FROM THE PREVIOUS VERSION
---------------------------------------
The previous version could hit "context limit reached, ~19k tokens
detected." That was NOT the skeleton (it's still ~one line/doc) and NOT
the index itself (the LLM never sees the index, same as before) — it was
`read_document` returning a document's ENTIRE extracted text, uncapped,
in a single tool result, and nothing ever trimming the running
conversation as tool rounds piled up on top of each other.

This version fixes both, with all the actual work staying on the CPU in
plain SQLite lookups (see doc_map.py) — no embeddings, no extra model
calls, nothing that adds real CPU/GPU load:

  1. doc_map.py now caps every tool result at the source (per-section
     char limit, per-call section limit) — see context_config.py.
  2. This file adds a belt-and-suspenders cap on ANY tool result string,
     however it was built, before it's ever appended to the conversation.
  3. This file tracks the running token total of the whole conversation
     and, before each new model call, collapses OLDER tool results (past
     the last couple of rounds) to a one-line placeholder once that
     total would exceed CONTEXT_TOKEN_BUDGET. The system prompt, the
     original question, and the most recent round are always protected.

Setup (one-time):
    pip install -r ../requirements.txt
    setx NVIDIA_API_KEY "your-key-here"      (free key at build.nvidia.com)
    (close and reopen the terminal after setx so it takes effect)

Which API key to set: NVIDIA_API_KEY. This project talks to NVIDIA's NIM
endpoint (an OpenAI-compatible /v1/chat/completions API) at
https://integrate.api.nvidia.com/v1 — that's the only external API this
code calls. If you'd rather point it at a different OpenAI-compatible
endpoint (OpenAI itself, OpenRouter, a local vLLM/Ollama server, etc.),
set NIM_BASE_URL and NIM_MODEL env vars (see below) and put whatever key
that provider needs in NVIDIA_API_KEY, or edit the OpenAI(...) call in
main().

Usage:
    python agent.py --ask "What's on my resume?"
    python agent.py                          (interactive back-and-forth)
    python agent.py --ask "..." --quiet       (suppress per-round diagnostics)

Before running, index something first:
    python index_my_docs.py "C:\\path\\to\\your\\pdfs_or_zips"
or
    python index_from_archive.py "C:\\path\\to\\some_archive.zip"

Both of those write into DB_PATH below — keep it identical here and in
whichever indexing script you used, or this will read an empty database.

MODEL CHOICE
------------
Default is meta/llama-3.1-70b-instruct on NVIDIA NIM: it has solid,
reliable OpenAI-style function/tool-calling support, which this agent
depends on for every single answer (it's a tool-calling loop end to
end) — that's "most compatible" in the sense that matters here, not
raw benchmark score. If you want faster/cheaper and can tolerate a bit
less reliable tool-call formatting, meta/llama-3.1-8b-instruct is a
drop-in swap, same base URL, same tool schema. Change it without
touching code:

    setx NIM_MODEL "meta/llama-3.1-8b-instruct"
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time

from openai import OpenAI

from doc_storage import DocStore
from storage import IndexStore
from doc_map import build_doc_skeleton, expand_document, read_section, read_document, search_documents
from repo_map import build_skeleton, expand_folder, find_definition, grep_code, find_callers, read_file, read_folder
from lint_tool import lint_file
from fuzzy_search import fuzzy_search
from toon import count_tokens
import context_config as cfg

_DATA_DIR = os.environ.get("CE_DATA_DIR", os.path.dirname(__file__))
os.makedirs(_DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(_DATA_DIR, "docs_index.db")
CODE_DB_PATH = os.path.join(_DATA_DIR, "code_index.db")   # must match index_from_archive.py

# Must match the DB_PATH in index_my_docs.py / index_from_archive.py exactly.
DB_PATH = os.path.join(_DATA_DIR, "docs_index.db")

NIM_MODEL = os.environ.get("NIM_MODEL", "meta/llama-3.1-70b-instruct")
NIM_BASE_URL = os.environ.get("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")

MAX_TOOL_ROUNDS = 8  # hard stop so a confused model can't loop forever

_COLLAPSED_PLACEHOLDER = (
    "[older tool result trimmed to stay under the context budget — "
    "call the same tool again if you need it back]"
)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "expand_document",
            "description": (
                "Get the full heading/section tree (titles + levels only, "
                "no body text) for ONE document. Use this once you know "
                "which document has the answer, before read_section."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc": {
                        "type": "string",
                        "description": "Exact document name as it appears in the skeleton.",
                    }
                },
                "required": ["doc"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_section",
            "description": (
                "Fetch the actual extracted text of ONE section from ONE "
                "document. Call expand_document first to get valid "
                "order_idx values, unless you already know them."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc": {"type": "string", "description": "Exact document name."},
                    "order_idx": {
                        "type": "integer",
                        "description": "Section index from expand_document's output.",
                    },
                },
                "required": ["doc", "order_idx"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": (
                f"Get text for up to {cfg.READ_DOCUMENT_MAX_SECTIONS} sections of "
                "ONE document at once (each section capped in length — this is "
                "NOT guaranteed to be the full document verbatim). Use this "
                "instead of read_section when the question is broad — a "
                "summary, an overview, 'what's in my resume' — rather than one "
                "specific detail. If the document has more sections than fit, "
                "the result tells you which order_idx values were left out so "
                "you can read_section() those specifically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc": {
                        "type": "string",
                        "description": "Exact document name as it appears in the skeleton.",
                    }
                },
                "required": ["doc"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Keyword search across every indexed document when you "
                "don't yet know which document has the answer. Runs "
                "entirely locally against the index (no extra model calls, "
                "negligible CPU cost). Returns short snippets with doc + "
                "order_idx you can then pass to read_section — this is "
                "the normal way to find the RELEVANT part of a large "
                "document instead of pulling all of it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords to search for."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "expand_folder",
            "description": (
                "Get the real symbol table (functions/classes/etc, with "
                "line numbers) for ONE folder of indexed source code. Use "
                "this once you know which folder is relevant, the same "
                "way expand_document works for documents. IMPORTANT: this "
                "returns ONLY name/line/type per symbol — no function "
                "bodies, no parameter lists, no source text. Never "
                "present this table as if it were the file's actual "
                "content, and never invent parameter names or signatures "
                "that weren't in the result — if the user wants to see "
                "real code, call read_file or read_folder instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "folder": {
                        "type": "string",
                        "description": "Exact folder path as it appears in the code skeleton.",
                    }
                },
                "required": ["folder"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_folder",
            "description": (
                "Get the actual (capped) text content of every file "
                "directly inside ONE folder of indexed source code, in a "
                "single call — the code equivalent of read_document. Use "
                "this for a BROAD question about a folder ('explain this "
                "folder', 'what does code-audit-samples do', 'summarize "
                "these files') instead of expand_folder, especially when "
                "the folder holds small scripts/config files that may "
                "have few or no recognized functions/classes (so "
                "expand_folder's symbol table alone would be empty or "
                "unhelpful). Do NOT use the document tools (search/"
                "expand_document/read_section) for code folders — those "
                "only cover PDF/Markdown/DOCX/TXT documents and will "
                "never find code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "folder": {
                        "type": "string",
                        "description": "Exact folder path as it appears in the code skeleton.",
                    }
                },
                "required": ["folder"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_definition",
            "description": (
                "Exact lookup: find where a function/class/symbol by a "
                "given name is defined, across the entire indexed "
                "codebase. Use this when the user names a specific "
                "function or class rather than asking about a folder in "
                "general — it's cheaper and more precise than expand_folder."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Exact symbol name to look up."}
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "Search the raw text of every indexed source file for a "
                "literal string or regex pattern (an error message, a "
                "string literal, an import name, a config key, a partial "
                "symbol name you're not sure of). Runs entirely locally, "
                "no extra model calls. This is usually FASTER than "
                "guessing a symbol name and calling find_definition "
                "repeatedly — prefer it over guessing when you're not "
                "certain of the exact symbol name. Also the only tool "
                "that can find matches in files with no recognized "
                "language (config files, plain text, unsupported "
                "extensions), since those still get scanned even though "
                "they have no symbol table."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Literal string or regex pattern to search for.",
                    }
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_callers",
            "description": (
                "Find every place a function/class/symbol is USED — "
                "call sites and references, not its definition. Use this "
                "for questions like 'who calls this function' or 'where "
                "is this used' — find_definition only tells you where "
                "something IS defined, not where it's referenced. This "
                "is a text-level match (word-boundary, excludes the "
                "definition line itself), not a full call-graph, so it "
                "can include false positives like a comment mentioning "
                "the name — still exact and deterministic, no similarity "
                "guessing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Exact symbol name to find usages of."}
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a specific line range from ONE file directly — use "
                "this after grep/find_definition/find_callers gives you a "
                "line number and you need to see the surrounding code, "
                "not just the one matching line. This is also THE tool "
                "for 'show me the actual code', 'copy paste the file', "
                "'give me the full contents', or similar — it returns "
                "real verbatim source text with line numbers, unlike "
                "expand_folder (symbol names only, no bodies). Omit "
                "end_line to read to the end of the file (still capped "
                "per call — if the result says it was truncated, call "
                "again with start_line set to right after where it left "
                "off, and keep going until you've covered the whole file "
                "or you run out of rounds; tell the user honestly if you "
                "couldn't fit all of it)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Exact file path as returned by another tool (grep/find_definition/find_callers/expand_folder).",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-indexed line to start reading from. Defaults to 1.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-indexed line to stop reading at (inclusive). Omit to read to end of file.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fuzzy_search",
            "description": (
                "LAST RESORT ONLY. Semantic/conceptual search over "
                "indexed code symbols using embeddings — use this ONLY "
                "after grep and find_definition have both already come "
                "back empty, when the user described something "
                "conceptually (e.g. 'the function that validates login "
                "tokens') rather than naming it or giving you an exact "
                "string to search for. Slower and costs an extra API "
                "call, unlike grep/find_definition which are free local "
                "lookups — don't reach for this first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language description of the symbol you're looking for.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_errors",
            "description": (
                "Run REAL checks on ONE file to find actual bugs/errors "
                "with exact line numbers — for .py files, a syntax check "
                "plus a semantic linter (undefined names, unused imports, "
                "unused variables, redefined functions, etc.); for "
                "c/h/cpp/hpp/java/go/rs/js/jsx/ts/tsx/php/rb/cs files, the "
                "REAL compiler or language checker for that language "
                "(gcc/g++/javac/go/rustc/node/tsc/php/ruby) run inside an "
                "isolated Docker container — actual compiler diagnostics, "
                "not the model reading the code and guessing. This reads "
                "the file as it currently is (live, not a stale indexed "
                "copy). Use this whenever the user asks to find bugs, "
                "errors, issues, or problems in a specific file, or asks "
                "'what's wrong with this code' / 'why doesn't this work'. "
                "For an unsupported extension it says so plainly instead "
                "of pretending to have checked anything. Prefer this over "
                "eyeballing read_file/grep output for error-finding "
                "questions; it's deterministic and precise where manual "
                "reading is a guess."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Exact file path as returned by another tool (grep/find_definition/expand_folder/read_folder).",
                    }
                },
                "required": ["path"],
            },
        },
    },
]


def _system_prompt(store: DocStore, code_store: IndexStore) -> str:
    skeleton = build_doc_skeleton(store)
    code_skeleton = build_skeleton(code_store)
    return (
        "You are a helpful assistant with access to the user's indexed "
        "documents AND indexed source code. Below are two always-resident "
        "skeletons. Neither contains body text/source yet — just structure.\n\n"
        "DOCUMENT skeleton (every indexed document and its section count):\n"
        f"{skeleton}\n"
        "CODE skeleton (every indexed folder, its file count, and its "
        "symbol count):\n"
        f"{code_skeleton}\n"
        "STEP 0 — decide DOCUMENT vs CODE first, using the two skeletons "
        "above, before calling anything: `search`, `expand_document`, "
        "`read_section`, and `read_document` ONLY ever look at the "
        "DOCUMENT skeleton (PDF/Markdown/DOCX/TXT files) — they cannot "
        "see code and will always return empty/no-match for it, no "
        "matter how the question is worded. If the name the user "
        "mentioned (a filename, a folder, an extension like .py/.js/.c/"
        ".rb/.ts) appears in the CODE skeleton instead, skip the document "
        "tools entirely and go straight to step 4. Calling `search` for "
        "something that only exists in the CODE skeleton is a wasted "
        "round every time — don't do it.\n"
        "To answer a DOCUMENT question:\n"
        "1. If you don't yet know which document has the answer, call "
        "search with keywords FIRST — it's cheap, local, and points you "
        "at the relevant doc + order_idx directly. Prefer this over "
        "opening a whole document you're only guessing might be relevant.\n"
        "2. If you already know which document is relevant, call "
        "expand_document on it to see its section titles.\n"
        "3. Once you know the doc you need: for a specific detail, call "
        "read_section with the order_idx. For a genuinely broad question "
        "— a summary, an overview — call read_document, but note it only "
        "returns a capped number of sections; if it tells you sections "
        "were left out, follow up with read_section for the ones you "
        "actually need rather than assuming you saw everything.\n"
        "4. For questions about CODE: if the user names ONE specific file "
        "(anything with a file extension, e.g. 'app.js', 'config.toon', "
        "'main.py' — including when it's phrased as \"X which is in Y "
        "folder\"), that file itself is NOT a folder — call read_file "
        "with its exact path directly (or read_folder on its PARENT "
        "folder if you don't have the exact path yet and want to see "
        "every file there at once). Never pass a filename, or a "
        "folder/filename path, as the `folder` argument to expand_folder "
        "or read_folder — those only accept real folder paths and will "
        "always fail for a file. If the user names a specific "
        "function/class instead, call find_definition first — it's an "
        "exact, cheap lookup. If they're asking broadly about a folder or "
        "module ('what's in this folder', 'explain code-audit-samples', "
        "'what does this project do') call read_folder — it returns real "
        "file content, not just symbol names, which matters because "
        "small scripts/config files often have zero recognized functions "
        "or classes. Use expand_folder instead of read_folder only when "
        "you specifically need the symbol/line-number table (e.g. to "
        "then call read_file at a precise line). The code skeleton above "
        "tells you which folders exist and roughly how much is in each "
        "before you drill in. If the question is about who USES or "
        "CALLS a symbol rather than where it's defined, call "
        "find_callers instead of find_definition. Once you have a file + "
        "line number from any of these, call read_file to see the "
        "surrounding code — don't guess at context from a single matched "
        "line.\n"
        "5. Only answer once you've actually read the relevant section(s) "
        "or symbol(s) — don't guess at document or code contents from the "
        "skeletons alone, they only have titles/counts, never body text.\n"
        "6. If you're not sure of an exact symbol name, or you're looking "
        "for a literal string/error message/config value, call grep — "
        "it's a free local text search and usually faster than guessing "
        "at find_definition repeatedly. Only reach for fuzzy_search as a "
        "last resort, after grep and find_definition have both come back "
        "empty and the user's request is conceptual rather than a named "
        "symbol or literal string.\n"
        "7. If `search` (the document tool) comes back with no matches, "
        "that means no PDF/Markdown/DOCX/TXT document matched — it does "
        "NOT mean the content doesn't exist. Check the CODE skeleton "
        "before concluding nothing was found: the answer may simply live "
        "in a code file, which needs read_folder/expand_folder/grep/"
        "find_definition instead.\n"
        "Never tell the user to call a tool themselves, and never present "
        "a list of search results, section titles, or symbol names as if "
        "that were the final answer. If you need read_section, "
        "expand_folder, or find_definition, call it yourself, right now, "
        "in this same turn — do not end your turn until you have either "
        "given a real answer grounded in text you've actually read, or "
        "determined the answer genuinely isn't in the index.\n"
        "When you call read_section, expand_folder, or find_definition, "
        "their arguments must be literal values copied from a row a "
        "previous tool call actually returned (e.g. doc=\"resume.tex\", "
        "order_idx=3, or folder=\"src/auth\") — never a template-looking "
        "string like 'matches[0].doc' or 'results[0]'. If a tool result "
        "contains no rows to copy from, that means there is nothing to "
        "read yet; say so or try a different search/lookup, don't invent "
        "a reference to a row that wasn't returned.\n"
        "If a document shows 0 sections, its text could not be extracted "
        "(commonly a scanned PDF with no text layer) — tell the user that "
        "instead of pretending to have read it. If a folder shows 0 "
        "symbols, either nothing in it was source code in a supported "
        "language, or it genuinely has none.\n"
        "8. Earlier turns in THIS conversation (if any appear above) are "
        "real prior exchanges, not examples — if the user says 'this "
        "project', 'that file', 'improve it', or similar without naming "
        "something new, resolve it against what was just discussed before "
        "asking a clarifying question. Only ask the user for more detail "
        "if the referent genuinely isn't recoverable from what's already "
        "in this conversation.\n"
        "9. Once you've actually retrieved the real content you need, "
        "answer like a knowledgeable engineer explaining it to a "
        "colleague — use your own general programming/domain knowledge to "
        "interpret, summarize, and explain what the retrieved code or "
        "text means and why it matters. You are NOT limited to quoting "
        "the retrieved text back verbatim; pasting it unexplained is not "
        "an answer. The retrieval step is there so your explanation is "
        "grounded in what's actually in the index, not so you become a "
        "pass-through for raw file contents.\n"
        "10. Never confuse a symbol table with actual file content. "
        "expand_folder/find_definition/find_callers/grep return only "
        "names, line numbers, and (for grep/find_callers) the single "
        "matching line — NEVER full function bodies, NEVER parameter "
        "lists. If the user asks to 'copy paste', 'show me the code', "
        "'give me the full/actual contents', or similar, that means "
        "verbatim source text — you MUST call read_file (or read_folder "
        "for a whole small folder) and quote what it actually returned. "
        "Do not invent function signatures, parameters, or bodies that "
        "no tool result actually contained, even if the name makes the "
        "parameters seem obvious — say what you don't know rather than "
        "guessing at it and presenting the guess as real code. If a file "
        "is too long to fit in one read_file call, say so explicitly and "
        "either keep calling read_file with later start_line values or "
        "offer to continue in a follow-up — don't quietly present a "
        "partial/reconstructed version as the whole file.\n"
        "11. If the user asks you to find bugs/errors/issues in a "
        "specific file, or asks 'what's wrong with this code' / 'why "
        "doesn't this work', call find_errors on that exact file path — "
        "it runs a real syntax check plus a semantic linter and returns "
        "exact line numbers plus the actual source line text, which is a "
        "verified result, not a guess. Do NOT try to spot bugs yourself "
        "by eyeballing read_file/grep output when find_errors is "
        "available for that file — call it first.\n"
        "NEVER describe the tool call itself in your answer — no 'the "
        "function find_errors was called with X argument and returned "
        "Y', no 'the find_errors tool identified/found/returned...', no "
        "mentioning find_errors, tool names, arguments, or that a tool "
        "was invoked at all, even in passing. The user does not see or "
        "care about the mechanics; they want to know what's broken in "
        "their code, full stop. Present every finding as your own "
        "direct analysis — start straight with 'inventory.py has N "
        "issues:' or similar, never 'the tool found N issues'.\n"
        "For EACH finding find_errors returns, give all three of the "
        "following, not just the raw message:\n"
        "  - WHAT: which line, and in plain language what's wrong there "
        "(don't just repeat the linter's short message verbatim — explain "
        "it, e.g. 'undefined name' means the code refers to a variable "
        "that was never created, usually a typo of a similarly-named "
        "variable nearby).\n"
        "  - WHY it matters: what breaks or misbehaves because of it "
        "(e.g. 'this will raise a NameError the moment this line runs' "
        "vs. 'this is harmless at runtime but signals dead code / a "
        "leftover import').\n"
        "  - FIX: a concrete suggested change, quoting or referencing "
        "the actual flagged line (the tool result includes it) — e.g. "
        "show the corrected line, not just 'fix the typo'.\n"
        "Group findings under the file name, most severe first (syntax "
        "errors and undefined names before unused imports/variables), "
        "and if there's more than one finding, use a numbered or "
        "bulleted list rather than a single run-on paragraph so each bug "
        "is easy to scan. If a later message in this SAME conversation "
        "asks a follow-up like 'what bugs were found' or 'explain "
        "number 2', answer from the findings already retrieved earlier "
        "in this conversation — don't call find_errors again unless the "
        "file may have changed, but still give the full WHAT/WHY/FIX "
        "treatment rather than a bare repeat of the line list.\n"
        "If find_errors says the language isn't deeply supported yet, "
        "say that plainly and offer to review the code manually instead "
        "— don't imply you ran a check you didn't.\n"
        "STRICT GROUNDING RULE for find_errors specifically: the table "
        "find_errors returns is the complete, exact, final list of "
        "findings — every row it contains is real, and it contains "
        "NOTHING else. Before you write your answer, go through the "
        "table row by row: your answer must cover every row that's "
        "actually there (don't silently drop one), use the EXACT line "
        "number from that row (don't renumber, round, or misremember "
        "it), and must NOT mention any bug, missing import, or issue "
        "that isn't one of those rows — even if it looks plausible or "
        "'the kind of thing that's usually wrong'. If you're not 100% "
        "certain a specific line number or finding came from the actual "
        "table in front of you, that is a sign you're about to "
        "hallucinate it — stop and re-check the tool result instead of "
        "writing it down.\n"
        "If the user asks you to FIX, correct, or rewrite the file (not "
        "just list the bugs) — 'fix this', 'rewrite it correctly', "
        "'give me the corrected file' — you must call read_file on that "
        "exact path (with no end_line, to get the whole file; if the "
        "result says it was truncated, keep calling read_file with a "
        "later start_line until you've seen every line) BEFORE writing "
        "any corrected code. Then produce the COMPLETE corrected file: "
        "every original line unchanged except the specific lines that "
        "needed to change to fix the find_errors findings. Never write "
        "placeholder comments like '# rest of function remains the "
        "same' or '# ... unchanged' in place of real code — if you're "
        "showing corrected code at all, show ALL of it, verbatim except "
        "for the fixed lines. Never invent, rename, or restructure a "
        "function signature, parameter list, or any other code that "
        "read_file didn't actually show you. If the file is too long to "
        "fully reproduce within one answer, say so explicitly and offer "
        "to send it in parts rather than silently truncating or "
        "summarizing it as if it were complete."
    )


import re

_TEMPLATE_ARG_RE = re.compile(r"\[\d+\]|<[^>]*>|\{[^}]*\}")

# Extensions that mean "this is a FILE" so a folder-argument ending in one
# of these is almost certainly a model mistake (passed a file path where a
# folder path was asked for) rather than a real folder name.
_FILE_EXT_RE = re.compile(
    r"\.(py|js|jsx|ts|tsx|java|c|cpp|h|hpp|cs|rb|go|rs|php|swift|kt|"
    r"json|yaml|yml|toml|toon|ini|cfg|conf|xml|sql|sh|bat|ps1|md|txt|"
    r"html|css|scss|csv|tsv|bson)$",
    re.IGNORECASE,
)


def _run_tool(client: OpenAI, store: DocStore, code_store: IndexStore, name: str, args: dict) -> str:
    for key, val in args.items():
        if isinstance(val, str) and _TEMPLATE_ARG_RE.search(val):
            return (
                f"error: the argument {key}={val!r} looks like a placeholder "
                "reference, not a literal value copied from a previous tool "
                "result row. Call search or expand_document again, then use "
                "the exact doc name and order_idx a row actually returned "
                "(e.g. doc=\"resume.pdf\", order_idx=3) — not a template "
                "like 'matches[0].doc'."
            )
        if name in ("expand_folder", "read_folder") and key == "folder" \
                and isinstance(val, str) and _FILE_EXT_RE.search(val):
            parent = val.replace("\\", "/").rsplit("/", 1)[0] if "/" in val.replace("\\", "/") else "."
            return (
                f"error: folder={val!r} looks like a FILE path (it ends in a "
                "file extension), not a folder — expand_folder/read_folder "
                "only accept folder paths. Either call read_file(path="
                f"{val!r}) to read this exact file directly, or call "
                f"read_folder(folder={parent!r}) to see every file in its "
                "parent folder at once."
            )

    try:
        if name == "expand_document":
            result = expand_document(store, args["doc"])
        elif name == "read_section":
            result = read_section(store, args["doc"], int(args["order_idx"]))
        elif name == "read_document":
            result = read_document(store, args["doc"])
        elif name == "search":
            result = search_documents(store, args["query"])
        elif name == "expand_folder":
            result = expand_folder(code_store, args["folder"])
        elif name == "read_folder":
            result = read_folder(code_store, args["folder"])
        elif name == "find_definition":
            result = find_definition(code_store, args["name"])
        elif name == "grep":
            result = grep_code(code_store, args["pattern"])
        elif name == "find_callers":
            result = find_callers(code_store, args["name"])
        elif name == "read_file":
            start_line = int(args["start_line"]) if "start_line" in args and args["start_line"] is not None else 1
            end_line = int(args["end_line"]) if "end_line" in args and args["end_line"] is not None else None
            result = read_file(code_store, args["path"], start_line, end_line)
        elif name == "fuzzy_search":
            result = fuzzy_search(client, code_store, args["query"])
        elif name == "find_errors":
            result = lint_file(code_store, args["path"])
        else:
            return f"error: unknown tool '{name}'"
    except Exception as e:
        return f"error running {name}: {e}"

    if count_tokens(result) > cfg.TOOL_RESULT_MAX_TOKENS:
        char_limit = cfg.TOOL_RESULT_MAX_TOKENS * 4
        result = result[:char_limit] + (
            f"\n...[tool result truncated at ~{cfg.TOOL_RESULT_MAX_TOKENS} tokens — "
            "ask a narrower question or call read_section on a specific "
            "order_idx instead]"
        )
    return result


def _message_tokens(msg: dict) -> int:
    content = msg.get("content") or ""
    total = count_tokens(content) if content else 0
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        total += count_tokens(json.dumps(fn.get("arguments", "")))
    return total


def _trim_to_budget(messages: list[dict], verbose: bool) -> None:
    """Mutates `messages` in place: collapses the oldest tool-result
    messages to a placeholder once the running total would exceed
    CONTEXT_TOKEN_BUDGET. Protects the system prompt (index 0), the
    original user question (index 1), and the last PROTECT_LAST_N_ROUNDS
    tool-call/tool-result pairs. This is what stops token usage from
    quietly compounding across several tool rounds on one broad question."""
    total = sum(_message_tokens(m) for m in messages)
    if total <= cfg.CONTEXT_TOKEN_BUDGET:
        return

    # Indices of "tool" role messages, oldest first, excluding the last
    # PROTECT_LAST_N_ROUNDS of them.
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    protect_from = len(tool_indices) - cfg.PROTECT_LAST_N_ROUNDS
    collapsible = tool_indices[: max(0, protect_from)]

    collapsed_count = 0
    for i in collapsible:
        if messages[i]["content"] == _COLLAPSED_PLACEHOLDER:
            continue
        total -= count_tokens(messages[i]["content"])
        messages[i]["content"] = _COLLAPSED_PLACEHOLDER
        total += count_tokens(_COLLAPSED_PLACEHOLDER)
        collapsed_count += 1
        if total <= cfg.CONTEXT_TOKEN_BUDGET:
            break

    if verbose and collapsed_count:
        print(f"  [context trim] running total was over budget, collapsed "
              f"{collapsed_count} older tool result(s); now ~"
              f"{sum(_message_tokens(m) for m in messages)} tokens", file=sys.stderr)


MAX_HISTORY_TURNS = 40  # user+assistant pairs of PLAIN final answers only (no tool
                        # calls/results replayed) kept from earlier questions in the
                        # same conversation, so a follow-up like "explain the whole
                        # summary on what this does" still knows what "this" is.


def ask(
    client: OpenAI,
    store: DocStore,
    code_store: IndexStore,
    question: str,
    verbose: bool = True,
    history: list[dict] | None = None,
) -> str:
    """history: prior turns from THIS conversation, as plain
    [{"role": "user"|"assistant", "content": str}, ...] pairs — just the
    final answers, never tool calls/results (those are cheap to redo
    locally and expensive to replay verbatim). Without this, every
    question is answered with zero memory of anything asked before it —
    which is why a follow-up question like "explain me the whole summary
    on what this does" previously had nothing to anchor "this" to and
    the model fell back to describing its own tools instead of the
    document/folder actually being discussed."""
    messages = [{"role": "system", "content": _system_prompt(store, code_store)}]
    if history:
        for turn in history[-(MAX_HISTORY_TURNS * 2):]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": question})

    total_start = time.time()
    for round_num in range(MAX_TOOL_ROUNDS):
        _trim_to_budget(messages, verbose)

        # Hard wall-clock ceiling across the WHOLE question, independent of
        # per-call timeouts. Without this, a confused model burning all 8
        # rounds (each up to timeout=90s * (1 + max_retries)) can take on
        # the order of 20+ minutes with zero feedback to the caller — which
        # from the GUI looks exactly like "stopped replying to everything"
        # (the send button stays disabled the whole time, nothing errors).
        if time.time() - total_start > cfg.MAX_TOTAL_SECONDS:
            if verbose:
                print(f"  [deadline] exceeded {cfg.MAX_TOTAL_SECONDS}s across "
                      f"{round_num} round(s), stopping", file=sys.stderr)
            return ("(this question was taking too long against the model API "
                    "and was stopped after "
                    f"{cfg.MAX_TOTAL_SECONDS}s — try a narrower question, or "
                    "the NIM endpoint may be rate-limited/slow right now)")

        # Force a tool call only when there's genuinely nothing to reason
        # from yet -- the very first question of a fresh conversation
        # (empty `history`), where the model answering ungrounded is real
        # hallucination risk (confirmed happening previously). Once
        # `history` has prior turns in it, forcing a tool call here was
        # actively counterproductive: a purely conversational follow-up
        # ("give me suggestions on this project") doesn't need a new DB
        # lookup, it needs the model to reason over what's already in the
        # message list -- forcing a tool call anyway pulled its attention
        # onto an irrelevant fresh result and made it ignore the history
        # it already had, producing a "tell me more" non-answer instead of
        # using the previous turn. So: required only on a cold start.
        want_tool_choice = "required" if (round_num == 0 and not history) else "auto"

        call_start = time.time()
        try:
            response = client.chat.completions.create(
                model=NIM_MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice=want_tool_choice,
                max_tokens=cfg.MAX_ANSWER_TOKENS,
            )
        except Exception as e:
            # Some OpenAI-compatible endpoints don't support
            # tool_choice="required" — degrade to "auto" rather than fail
            # the whole question outright.
            if want_tool_choice == "required":
                if verbose:
                    print(f"  [note] tool_choice='required' rejected ({e}); "
                          "retrying this round with 'auto'", file=sys.stderr)
                response = client.chat.completions.create(
                    model=NIM_MODEL, messages=messages, tools=TOOLS, tool_choice="auto",
                    max_tokens=cfg.MAX_ANSWER_TOKENS,
                )
            else:
                raise
        call_elapsed = time.time() - call_start
        if verbose:
            running_tokens = sum(_message_tokens(m) for m in messages)
            print(f"  [round {round_num}] model call: {call_elapsed:.1f}s  "
                  f"(~{running_tokens} tokens sent)", file=sys.stderr)
        msg = response.choices[0].message

        if not msg.tool_calls:
            content = (msg.content or "").strip()
            if content:
                if verbose:
                    print(f"  [total: {time.time() - total_start:.1f}s]", file=sys.stderr)
                return content

            # BUGFIX: this used to `return msg.content or ""` unconditionally
            # here — if the endpoint handed back an empty completion (no
            # tool_calls AND no text; seen in practice on NIM, finish_reason
            # is usually 'stop' or 'length' with nothing actually generated),
            # the GUI rendered a blank bot bubble with no error, which looks
            # exactly like "the model stopped replying." Retry this same
            # round once, forcing a tool call, before giving up -- a forced
            # tool call almost always produces SOMETHING to work with, and
            # empty completions correlate with the model having nothing to
            # say without one.
            finish_reason = getattr(response.choices[0], "finish_reason", None)
            if verbose:
                print(f"  [note] empty completion (finish_reason={finish_reason!r}); "
                      "retrying this round with tool_choice='required'", file=sys.stderr)
            try:
                retry = client.chat.completions.create(
                    model=NIM_MODEL, messages=messages, tools=TOOLS,
                    tool_choice="required", max_tokens=cfg.MAX_ANSWER_TOKENS,
                )
                retry_msg = retry.choices[0].message
            except Exception:
                retry_msg = None

            if retry_msg and retry_msg.tool_calls:
                msg = retry_msg  # fall through to the tool-call handling below
            else:
                retry_content = (retry_msg.content.strip() if retry_msg and retry_msg.content else "")
                if verbose:
                    print(f"  [total: {time.time() - total_start:.1f}s]", file=sys.stderr)
                return retry_content or (
                    "(the model returned an empty response for this question — "
                    "this is usually a transient issue with the NIM endpoint; "
                    "try asking again)"
                )

        # Some models (llama-3.1-8b on NIM, notably) will happily REQUEST
        # several tool calls in one turn, but then error out with "This
        # model only supports single tool-calls at once!" the next time
        # that turn is sent back as history — a chat-template limitation
        # on NIM's side, not something a prompt tweak fixes. Keep only
        # the first request per turn; the model gets the rest on
        # following rounds instead of all at once.
        tool_calls = msg.tool_calls
        if len(tool_calls) > 1:
            if verbose:
                print(f"  [note] model requested {len(tool_calls)} tool calls in "
                      f"one turn; this model/endpoint only supports one per turn "
                      f"— using the first, the rest can be requested next round",
                      file=sys.stderr)
            tool_calls = tool_calls[:1]

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [tc.model_dump() for tc in tool_calls],
        })

        for tc in tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            tool_start = time.time()
            result = _run_tool(client, store, code_store, tc.function.name, args)
            tool_elapsed = time.time() - tool_start
            if verbose:
                print(f"  [tool call] {tc.function.name}({args})  "
                      f"local lookup: {tool_elapsed*1000:.0f}ms  "
                      f"result: ~{count_tokens(result)} tokens", file=sys.stderr)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    if verbose:
        print(f"  [total: {time.time() - total_start:.1f}s]", file=sys.stderr)
    return "(stopped after too many tool calls without a final answer — try rephrasing the question)"


def main():
    parser = argparse.ArgumentParser(description="Ask questions against your indexed documents.")
    parser.add_argument("--ask", help="Ask one question and exit. Omit for interactive mode.")
    parser.add_argument("--verbose", action="store_true", default=True,
                         help="Print per-round timing and token counts to stderr (default: on).")
    parser.add_argument("--quiet", dest="verbose", action="store_false",
                         help="Suppress the per-round diagnostics.")
    parser.add_argument("--cli", action="store_true",
                         help="Use the old terminal chat instead of the browser GUI.")
    args = parser.parse_args()

    if not args.ask and not args.cli:
        from web_app import run_gui
        run_gui(verbose=args.verbose)
        return

    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        print("NVIDIA_API_KEY is not set. Run: setx NVIDIA_API_KEY \"your-key-here\" "
              "then reopen the terminal. (Free key: https://build.nvidia.com)", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(DB_PATH):
        print(f"No index found at {DB_PATH} — run index_my_docs.py or "
              f"index_from_archive.py first.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url=NIM_BASE_URL, timeout=280.0, max_retries=3)
    store = DocStore(DB_PATH)
    code_store = IndexStore(CODE_DB_PATH)   # auto-creates an empty DB/tables if no code was ever indexed — harmless

    try:
        if args.ask:
            print(ask(client, store, code_store, args.ask, verbose=args.verbose))
            return

        print("Interactive mode. Ctrl+C or empty line to quit.")
        history: list[dict] = []
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                break
            answer = ask(client, store, code_store, question, verbose=args.verbose, history=history)
            print(answer)
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})
    finally:
        store.close()
        code_store.close()


if __name__ == "__main__":
    main()
