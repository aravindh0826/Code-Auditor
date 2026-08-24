# project-code-auditor

An agentic code/document auditor: upload an archive (zip/tar/rar/7z or a
folder of PDFs, DOCX, Markdown, or code), and query it through an LLM that
retrieves context lazily instead of stuffing the whole repo into the
prompt — with real compiler diagnostics (gcc, javac, go vet, rustc, tsc,
php -l, ruby -c, mcs) for non-Python files, run inside a locked-down,
network-isolated Docker container per check.

Full written design reference (sandbox → extraction → indexing → agentic
retrieval → TOON data format): **[`docs/pipeline-reference.html`](docs/pipeline-reference.html)**
— open it in a browser, it's a static self-contained page.

## Architecture

```
 archive / folder upload
          │
          ▼
 ┌────────────────────┐   Stage 01–02
 │  extraction-service │   sandbox checks (zip-bomb ratio, size caps, path
 │                     │   traversal, stream-abort) → format-aware extractor
 └────────────────────┘   (zip / tar / rar+7z) → ExtractionReport
          │
          ▼
 ┌────────────────────┐   Stage 03+
 │   context-engine    │   tree-sitter indexing (code) + format extractors
 │                     │   (docs) → lazy hierarchical skeleton → agentic
 │                     │   retrieval loop (NIM function-calling) → real
 │                     │   compiler diagnostics via docker/compiler/
 └────────────────────┘
          │
          ▼
      chat UI (Flask, :8765)
```

| Subproject | What it is | README |
|---|---|---|
| [`extraction-service/`](extraction-service/) | Sandbox + format-aware archive extraction. Fully implemented and tested for ZIP/TAR; RAR/7z implemented but untested (no fixtures bundled). | [extraction-service/README.md](extraction-service/README.md) |
| [`context-engine/`](context-engine/) | Indexing (tree-sitter for code, format-specific extractors for documents), content-addressed caching, lazy repo-map retrieval, the agentic chat loop, and the sandboxed multi-language compiler service. | [context-engine/README.md](context-engine/README.md) · [context-engine/README_FIX.md](context-engine/README_FIX.md) (workspace-isolation + code-search fix log) |

## Quickstart

### extraction-service

```bash
cd extraction-service
pip install -e ".[dev]"
PYTHONPATH=src pytest tests/ -v

# manual test against a real archive
PYTHONPATH=src python scripts/run_extraction_cli.py path/to/your.zip
```

### context-engine — dev server

```bash
cd context-engine
pip install -r requirements.txt
cd src
python demo.py ../sample_repo          # code pipeline demo
python demo_docs.py ../sample_docs     # document pipeline demo
python agent.py                        # runs the chat app without Docker;
                                        # find_errors will report Docker isn't
                                        # available for non-Python files in
                                        # this mode instead of pretending to
```

### context-engine — full stack (Docker, with the sandboxed compiler)

```bash
cd context-engine
cp ../.env.example .env        # fill in NVIDIA_API_KEY at minimum
docker compose build compiler  # builds the isolated compiler image
docker compose up -d --build app
```

Open `http://localhost:8765`. Uploaded files and both DuckDB/SQLite
indexes persist across restarts in the named volumes `uploaded_docs` and
`db_data`. See [`.env.example`](.env.example) for every configurable
variable (model, context budget, per-tool caps, timeouts).

## Repository layout notes

- **Runtime data is gitignored, on purpose.** `context-engine/src/uploaded_docs/`,
  its DuckDB/SQLite indexes, and the content-addressed cache are created
  by the running app, not checked into version control — see
  [`context-engine/README_FIX.md`](context-engine/README_FIX.md) for the
  bug this exact mistake caused previously (stale uploads following the
  project between machines).
- **`UnRAR.exe`** is vendored under both `extraction-service/` and
  `context-engine/src/` (needed by `rarfile` for `.rar` extraction on
  Windows). It ships under its own freeware license — see the adjacent
  `license.txt` in each folder — separate from this repo's license below.
- **`.vscode/settings.json`** files are checked in intentionally; they
  wire `context-engine`'s Python analyzer to `extraction-service/src` so
  cross-project imports resolve correctly in-editor. Not a personal
  preference file — safe to keep tracked.

## License

This repository's own code is licensed under the [MIT License](LICENSE)
unless noted otherwise. This is a default choice made while setting up
the repo — swap in whatever license actually applies before publishing
if MIT isn't what you intended. The vendored `UnRAR.exe` binaries are
**not** covered by that license; they remain freeware under their own
terms (see `license.txt` next to each copy).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md).