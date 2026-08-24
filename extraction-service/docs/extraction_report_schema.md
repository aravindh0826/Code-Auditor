# ExtractionReport — the extraction → indexing contract

This is the object the indexing team consumes. Defined in
`src/extraction/models/extraction_report.py`.

```python
ExtractionReport
├── source_format: str            # "zip" | "tar" | "rar_7z"
├── extraction_root: str          # absolute path to the normalized file tree
├── kept: list[KeptEntry]
│   ├── path: str                 # relative to extraction_root
│   └── size_bytes: int
├── dropped: list[DroppedEntry]
│   ├── path: str                 # original archive-internal path
│   ├── reason: DropReason        # enum, see below
│   └── detail: str
└── warnings: list[str]
```

`DropReason` values: `ignored_dir`, `binary_extension`, `size_exceeded`,
`path_traversal`, `parse_error`.

## Guarantees the indexing team can rely on

- Every path in `kept` is a real file that exists on disk at
  `os.path.join(extraction_root, entry.path)`.
- `extraction_root` is fully normalized — no symlinks pointing outside it,
  no `../` traversal, no archive-format-specific quirks leaking through.
- `source_format` tells you which extractor ran but **should not change
  how you process the output** — the whole point of convergence is that
  indexing treats all three the same way.
- If `dispatch()` raises `ExtractionRejected` instead of returning a
  report, the archive never reached extraction at all — there is no
  partial `ExtractionReport` to consume in that case.

## What indexing should NOT assume

- `kept` order is not guaranteed to match any particular directory
  traversal order — sort or walk `extraction_root` yourself if order matters.
- `warnings` is best-effort and not guaranteed to catch every anomaly —
  treat it as debugging context, not a completeness signal.
