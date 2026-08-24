# Contributing

This is a two-stage pipeline; most changes land in one of the two
subprojects, not the root.

## Project layout

- `extraction-service/` — sandbox + archive extraction (stages 01–02).
  Owned per-module; see the ownership table in its
  [README](extraction-service/README.md#module-ownership).
- `context-engine/` — indexing, retrieval, the agentic loop, and the
  compiler service (stages 03+). See its
  [README](context-engine/README.md) for the current state of each piece.

## Before you open a PR

1. **Tests.** `extraction-service` has a real pytest suite
   (`PYTHONPATH=src pytest tests/ -v`) — keep it green. `context-engine`'s
   correctness is currently checked via the two demo scripts
   (`demo.py`, `demo_docs.py`) plus manual verification against
   `uploaded_docs/code-audit-samples.zip`; if you touch the indexer or
   repo-map, re-run both and note the before/after in your PR description
   the way past fixes have (see `context-engine/README.md`'s changelog
   style).
2. **Don't commit runtime data.** `uploaded_docs/`, the DuckDB/SQLite
   index files, and the content-addressed cache are gitignored on
   purpose — see `context-engine/README_FIX.md` for exactly what goes
   wrong when they aren't. If your change adds a new generated file or
   directory, add it to the root `.gitignore` in the same PR.
3. **Secrets.** Never commit a real `.env` or API key. Update
   `.env.example` (with a placeholder value) if you add a new
   configuration variable, and document its default in the relevant
   README.
4. **Docker changes.** If you touch `docker-compose.yml` or either
   Dockerfile, confirm both `docker compose build compiler` and
   `docker compose up -d --build app` still succeed — `compiler_service.py`
   depends on the two images having matching expectations (see its
   comments on `CE_COMPILE_TMP_DIR`).

## Style

- Match the existing code: type hints where the surrounding file already
  uses them, docstrings on new public functions, and the
  explicit-truncation-never-silent-truncation convention used throughout
  `context_config.py` / `doc_map.py` for anything that caps output size.
- Keep module ownership boundaries in `extraction-service/` (sandbox /
  dispatcher / extractors / filters / models) intact — the models package
  is the contract other modules are built against; changes there need
  the widest review.