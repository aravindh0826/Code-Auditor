# context-engine — indexing + repo-map redesign, implemented

## Latest fixes (this pass)

1. **`find_errors` was checking a stale, indexed copy of the file, not the
   file itself.** Every read/grep/lint tool intentionally reads from the
   DuckDB index (so it still works after the on-disk upload is gone), but
   for bug-finding specifically that's backwards — if the file changed
   since it was indexed, the check ran against old text. `lint_tool.py`
   now reads the LIVE file under `uploaded_docs/` first, and only falls
   back to the index (with an explicit note saying so) if the file is no
   longer on disk.
2. **Real compilers for non-Python files, not model guessing.**
   `find_errors` used to say "not supported yet" for every extension but
   `.py`. `compiler_service.py` now runs the actual toolchain — gcc/g++,
   javac, go vet, rustc, tsc, php -l, ruby -c, mcs — inside an isolated,
   throwaway Docker container per check (`--network none`, memory/CPU/pid
   caps, hard timeout) and turns real compiler diagnostics into the same
   line-numbered findings table the Python checker already produced. See
   `docker/compiler/README.md`.
3. **Context budget was sized for an 8K model (5,000-token ceiling).**
   `context_config.py`'s caps are now sized for a 200K-token-class model
   (`CONTEXT_TOKEN_BUDGET` ≈ 190,000, larger per-tool caps throughout).
   The model chosen via `NIM_MODEL` must itself support that context
   window — this only removes the app's own artificial truncation, it
   can't expand a small model's real limit.
4. **Chat reliability**: the OpenAI client now retries transient
   failures (`max_retries=3`, up from 1) and the production Docker image
   runs under `gunicorn` with a worker timeout instead of Flask's dev
   server, so a hung upstream call gets recovered from automatically
   instead of leaving a request (and the thread handling it) stuck
   forever.
5. **`indexer.py` was silently dropping files with no recognized
   language/extension** — `.json`, `.yaml`, `.sql`, `.html`, `.ps1`,
   `.tsv`, `.csv`, `.bat`, `.css`, and similar files were never reaching
   even the Tier-3 raw-text fallback the module's own docstring
   promises, so they were invisible to the index (no symbols, not
   greppable, not in the skeleton). Verified against
   `uploaded_docs/code-audit-samples.zip` (26 files, 20+ extensions):
   before the fix, 6 files were dropped entirely; after, 25/26 are
   indexed (the remaining one, `config.bson`, is genuine binary and is
   skipped by design, the same way `.png`/`.exe`/`.db` already were).
6. **Re-uploading an archive with the same filename but different
   contents left stale files behind** — `dispatch()` extracts into
   `_extracted/<stem>/` but never clears it first, so a file removed
   from a new version of the zip stayed on disk and in the index
   forever. `index_my_docs._extract_archives()` now clears the stem's
   extraction folder (and the matching DB rows, when stores are passed
   in) before every extraction, so what's indexed always matches
   exactly what's in the archive you just uploaded.

`uploaded_docs/code-audit-samples.zip` was updated to the current
26-file sample set and `uploaded_docs/_extracted/code-audit-samples/`
was regenerated to match it exactly (no leftover files from the older,
19-file version of that archive).

## Running it in Docker (real deployment, not the dev server)

```bash
cd context-engine
docker compose build compiler   # builds the sandboxed compiler image
export NVIDIA_API_KEY="your-key-here"
docker compose up -d --build app
```

Open `http://localhost:8765`. `NVIDIA_API_KEY` and `NIM_MODEL` come from
the environment / a `.env` file next to `docker-compose.yml`. Uploaded
files and both DuckDB indexes persist in named volumes
(`uploaded_docs`, `db_data`) across restarts.

Running without Docker still works exactly as before (`python agent.py`)
— `find_errors` will just say Docker isn't available for non-`.py` files
in that mode, honestly, instead of pretending to have checked anything.


## Original redesign

Working code for the two redesigns from the handoff (sections 5 and 6):
lazy hierarchical repo map (context cost) and content-addressed cache
(parsing speed) — plus one fix to make "almost instant" actually true on
re-scans, not just after the expensive part is already done.

**Two pipelines, same shape, sharing `toon.py`/`cache.py`:**
- `storage.py` / `indexer.py` / `repo_map.py` — code, via tree-sitter.
- `doc_storage.py` / `doc_indexer.py` / `doc_map.py` / `doc_extractors.py`
  — **any document** (PDF, Markdown, DOCX, plaintext, and a plaintext
  fallback for anything else that decodes as text). Same stat→hash→cache
  fast path, same skeleton+expand+fetch-on-demand context shape, just
  "heading/section" standing in for "symbol/function."

**Cache format is TOON, not JSON.** The content-addressed cache
(`cache.py`) now stores and returns the exact TOON string that would be
served into context — a cache hit is a string fetch, not fetch-then-
reformat. `toon.py` gained quote-safe encoding (real CSV quoting under
the TOON header) plus `decode_table()` so cached rows round-trip back
into structured data, since document text routinely contains the commas
and newlines that code symbol names never did.

## What changed vs. the handoff doc

The handoff's Merkle-hash plan still reads and hashes every file's content
on every run to check what changed. This implementation adds a cheaper
check in front of that:

1. **`(size, mtime)` match** → skip entirely, zero I/O. This is the common
   case on a re-scan and is what makes it fast.
2. **Content hash matches, mtime moved** → update mtime, skip parsing.
3. **Hash found in the content-addressed cache** (vendored/generated files
   only — see `cache.is_cacheable`) → reuse cached symbols, skip parsing.
4. **Otherwise** → actually parse with tree-sitter.

The skeleton (repo map) is also no longer recomputed per query — it's a
`folder_skeleton` row in SQLite, rewritten only for folders that changed,
so serving it is a `SELECT`, not a walk over every symbol.

Demo run on a 4-file sample repo: a no-op re-scan went from 17.8ms (cold)
to 0.3ms, with zero files read. Real repos will show a bigger effect
because the flat map's token cost is linear in symbol count while the
skeleton's is roughly flat.

## Files

| File | What it is |
|---|---|
| `src/storage.py` | SQLite full index for **code** — files, symbols, folder skeleton rows |
| `src/indexer.py` | Code fast path (stat→hash→cache→tree-sitter parse) |
| `src/repo_map.py` | `build_skeleton()` + `expand_folder(path)` for code |
| `src/doc_storage.py` | SQLite full index for **any document** — documents, sections (with text), doc skeleton rows |
| `src/doc_extractors.py` | One extractor per format (pdf/md/docx/txt + plaintext fallback), all producing the same hierarchical Section shape |
| `src/doc_indexer.py` | Document fast path (stat→hash→cache→extract) |
| `src/doc_map.py` | `build_doc_skeleton()` + `expand_document(doc)` + `read_section(doc, i)` |
| `src/toon.py` | Quote-safe TOON encoder/decoder, shared by both pipelines |
| `src/cache.py` | Content-addressed cache storing **TOON, not JSON**, shared by both pipelines |
| `src/demo.py` | End-to-end proof against the code pipeline |
| `src/demo_docs.py` | End-to-end proof against the document pipeline |
| `sample_repo/`, `sample_docs/` | Throwaway fixtures used by the two demos |

## Run it

```bash
pip install -r requirements.txt
cd src
python demo.py ../sample_repo             # code pipeline
python demo_docs.py ../sample_docs        # document pipeline (any file type)
python demo_docs.py /path/to/your/pdfs    # point it at real textbooks
```

## What's still not done (deliberately — matches "measure before building")

- Only Python is registered in `LANGUAGE_BY_EXT` / `_get_parser`. Add more
  languages by `pip install tree-sitter-<lang>` and adding one line to
  each — the fast-path/cache/skeleton logic is language-agnostic.
- No `grep` / `find_callers` tools yet (`find_definition` is stubbed as an
  example of a second retrieval-tier tool alongside `expand_folder`).
- No real NIM tokenizer — still chars/4, same caveat as the handoff.
- `ThreadPoolExecutor` is used for the parallel parse pass since
  tree-sitter's C extension releases the GIL during parsing; swap to
  `ProcessPoolExecutor` if that stops being true for a language you add.
- The symbol cache is a local SQLite file here; the interface
  (`get`/`put` by hash) is what you'd point at Redis/S3 in production —
  nothing in `indexer.py` needs to change for that swap.

## Next steps, in order

1. **Run `demo_docs.py` against your real textbook PDFs** — this is the
   thing you asked to test. Point it at a folder of PDFs (mixed with
   other formats is fine) and it'll show the same cold/warm/edit numbers
   the code demo shows, plus the naive-dump-vs-skeleton token comparison
   on real chapter/section text.
2. **Point `LANGUAGE_BY_EXT` at your actual stack** for the code side —
   add tree-sitter grammars for whatever languages `extraction-service`
   needs, register them in `indexer.py`.
3. **Wire `expand_folder`/`expand_document`/`read_section`/`grep` into the
   agentic loop** (section 04) as actual tool-call schemas for NIM's
   function calling — the Python functions are the implementation; you
   still need the JSON schema wrapper for tool-call args.
4. **Decide the cache backend** for production (local SQLite is fine for
   one instance; Redis/S3 if indexing and retrieval run on different
   machines or need to share the cache across users).
5. **The archive-extraction stage (zip/rar/sandbox) is intentionally not
   touched here** — per your note, that comes later; documents and code
   are indexed directly from a folder for now.
