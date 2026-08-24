"""
toon.py

TOON-style encoder/decoder: field names declared once, CSV-style rows.
Same shape described in the handoff (section 3) — used at the storage ->
context boundary (never for tool-call args, those stay JSON).

v2 change: now quote-safe. Code symbol tables never had commas or newlines
inside a field, so the original naive comma-join was fine. Generic document
sections do — a paragraph of extracted text routinely contains both — so
this uses real CSV quoting rules (RFC 4180 style, via Python's csv module)
underneath the TOON header line. Still one format, still "declare fields
once, rows below," just correct for arbitrary text now.

Also adds decode_table(), because the content-addressed cache (cache.py)
now stores TOON directly instead of JSON — writing a cache entry still
needs to encode, but reading one back needs to parse it into rows again.
"""

from __future__ import annotations
import csv
import io
import re


def toon_table(name: str, rows: list[dict], fields: list[str]) -> str:
    """Encode rows as a TOON table. Quote-safe for any field content
    (commas, newlines, quotes) — safe for both code symbols and raw
    extracted document text."""
    header = f"{name}[{len(rows)}]{{{','.join(fields)}}}:\n"
    if not rows:
        return header
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for r in rows:
        writer.writerow(["" if r.get(f) is None else str(r[f]) for f in fields])
    return header + buf.getvalue()


_HEADER_RE = re.compile(r"^(\w+)\[(\d+)\]\{([^}]*)\}:\s*$")


def decode_table(text: str) -> tuple[str, list[dict]]:
    """Inverse of toon_table(). Needed so the content-addressed cache can
    store TOON and still hand back structured rows to the caller."""
    first_nl = text.find("\n")
    header_line = text if first_nl == -1 else text[:first_nl]
    rest = "" if first_nl == -1 else text[first_nl + 1:]

    m = _HEADER_RE.match(header_line.strip())
    if not m:
        raise ValueError(f"not a valid TOON header: {header_line!r}")
    name, _count, field_str = m.groups()
    fields = field_str.split(",") if field_str else []

    rows = []
    if rest.strip():
        for parsed in csv.reader(io.StringIO(rest)):
            if not parsed:
                continue
            rows.append(dict(zip(fields, parsed)))
    return name, rows


def toon_table_with_path_dict(name: str, rows: list[dict], path_field: str,
                               other_fields: list[str]) -> str:
    """Path-dictionary lever from section 5: assign each distinct path an
    integer id once, rows reference the id instead of repeating the string.
    ~22% smaller on the flat map per the handoff's own benchmark."""
    paths = sorted({r[path_field] for r in rows})
    path_id = {p: i for i, p in enumerate(paths)}

    file_rows = [{"id": i, "path": p} for p, i in path_id.items()]
    file_table = toon_table("files", file_rows, ["id", "path"])

    sym_rows = [
        {**{f: r[f] for f in other_fields}, "file_id": path_id[r[path_field]]}
        for r in rows
    ]
    sym_table = toon_table(name, sym_rows, other_fields + ["file_id"])
    return file_table + sym_table


def count_tokens(text: str) -> int:
    """chars/4 heuristic — same as the handoff's benchmark script. Swap for
    the real NIM tokenizer before trusting absolute numbers (open item #3
    in the handoff)."""
    return max(1, -(-len(text) // 4))
