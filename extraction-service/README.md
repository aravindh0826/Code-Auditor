# extraction-service

Sandbox + format-aware archive extraction. This is stages **01 (Sandbox)**
and **02 (Extraction)** of the project-code-auditor pipeline — everything
from "user uploads a zip" up to "normalized file tree on disk +
`ExtractionReport`, ready for the indexing team."

## Quickstart

```bash
pip install -e ".[dev]"
PYTHONPATH=src pytest tests/ -v

# manual test against a real archive
PYTHONPATH=src python scripts/run_extraction_cli.py path/to/your.zip
```

## How it fits together

```
archive bytes
     │
     ▼
sandbox.run_checks()      ← 4 safety checks (zip-bomb ratio, size caps,
     │                        path traversal, [stream-abort during extract])
     ▼ (SafetyReport.passed?)
dispatcher.dispatch()     ← picks the right extractor by extension
     │
     ▼
ZipExtractor / TarExtractor / RarSevenZExtractor   ← format-specific strategy
     │
     ▼
ExtractionReport + normalized file tree on disk    ← handed to indexing
```

## Module ownership

| Module | Owner | What it does |
|---|---|---|
| `extraction/sandbox/` | Person A | 4 safety checks, run before any decompression |
| `extraction/dispatcher/` | Person A | routes a safety-checked archive to the right extractor |
| `extraction/extractors/` | Person B | ZIP (selective), TAR (streaming), RAR/7z (extract-then-prune) |
| `extraction/filters/` | shared | drop rules (`node_modules/`, binaries, oversized files) — used identically by all three extractors |
| `extraction/models/` | shared, lock down first | `SafetyReport`, `ExtractionReport` — the contracts everything else is built against |

## The contract (`ExtractionReport`)

This is the only thing the indexing team should need to read. See
[`docs/extraction_report_schema.md`](docs/extraction_report_schema.md).

## Notes on dependencies

- `.zip` / `.jar` / `.apk` — stdlib `zipfile`, no extra install
- `.tar` / `.tar.gz` / `.tar.bz2` — stdlib `tarfile`, no extra install
- `.rar` — `rarfile` (also needs the `unrar` CLI binary on the host)
- `.7z` — `py7zr` (pure Python, no external binary needed)

## What's stubbed vs. what's real

- The 4 sandbox checks, dispatcher, and ZIP/TAR extractors are fully
  implemented and covered by passing tests (`pytest tests/` — 12/12 green).
- `RarSevenZExtractor` is implemented against `rarfile`/`py7zr` but untested
  here since no sample `.rar`/`.7z` fixtures are bundled — add real samples
  under `tests/fixtures/rar_7z_samples/` and a test mirroring
  `test_end_to_end_extraction.py` before relying on it.
- `sandbox.apply_resource_limits()` sets CPU/memory `rlimit`s but the "no
  network access" isolation described in the pipeline doc is an
  OS/container-level guarantee this code cannot provide by itself — run
  the actual archive-reading step inside a locked-down subprocess or
  container in production.
