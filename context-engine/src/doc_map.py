"""
doc_map.py

Same three-tier shape as repo_map.py, for documents instead of code:

  build_doc_skeleton()  -> always resident. One row per document, counts
                            only. Read from doc_skeleton, not recomputed.
  expand_document(doc)  -> that document's full heading tree (cheap —
                            titles and levels only, no body text).
  read_section(doc, i)  -> the actual extracted text for ONE section.
                            Already sitting in storage from indexing time,
                            so this is a plain SELECT.
  read_document(doc)    -> text for several sections of ONE document in
                            one call, CAPPED (see context_config.py) so a
                            single broad question can't dump an entire
                            book into the prompt.
  search_documents(q)   -> local, CPU-only keyword search (SQL LIKE, no
                            embeddings, no extra compute) across every
                            section. This is the "find what's relevant"
                            step — everything downstream only ever reads
                            the handful of sections this points at.

Every function here returns a bounded amount of text. That boundedness
is the actual fix for "the whole DB gets handed to the LLM" — the raw
text lives in SQLite and stays there; only small, capped, on-demand
slices of it ever get serialized into a tool result.
"""

from __future__ import annotations
from doc_storage import DocStore
from toon import toon_table
import context_config as cfg


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    """Cut text at `limit` chars on a whitespace boundary where possible.
    Never silent — caller appends a visible marker when truncated=True."""
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    last_space = cut.rfind(" ")
    if last_space > limit * 0.6:  # don't chop a word-in-progress too eagerly
        cut = cut[:last_space]
    return cut, True


def build_doc_skeleton(store: DocStore) -> str:
    rows = [
        {"doc": doc, "sections": section_count}
        for doc, section_count in store.all_doc_skeletons()
    ]
    return toon_table("documents", rows, ["doc", "sections"])


def expand_document(store: DocStore, doc: str) -> str:
    doc = store.resolve_doc(doc) or doc
    headings = store.headings_for_doc(doc)
    rows = [{"order_idx": h.order_idx, "level": h.level, "title": h.title} for h in headings]
    return toon_table("headings", rows, ["order_idx", "level", "title"])


def read_section(store: DocStore, doc: str, order_idx: int) -> str:
    """Full text of exactly one section, capped at SECTION_TRUNCATE_CHARS.
    This is the pinpoint tool — if the model needs the rest of a
    truncated section, that's a signal the question needed a narrower
    section boundary, not a bigger cap."""
    doc = store.resolve_doc(doc) or doc
    section = store.get_section_text(doc, order_idx)
    if section is None:
        return "section[0]{title,text}:\n"
    text, truncated = _truncate(section.text, cfg.SECTION_TRUNCATE_CHARS)
    if truncated:
        text += f"\n...[truncated at {cfg.SECTION_TRUNCATE_CHARS} chars — section continues in the source document]"
    return toon_table("section", [{"title": section.title, "text": text}], ["title", "text"])


def read_document(store: DocStore, doc: str) -> str:
    """Text for up to READ_DOCUMENT_MAX_SECTIONS sections of ONE document,
    each individually capped at SECTION_TRUNCATE_CHARS. For broad
    questions ('summarize my resume') this is one tool call instead of
    one read_section call per section — but it is NOT the whole document
    verbatim. If the doc has more sections than the cap, a trailer row
    tells the model exactly which order_idx values it still hasn't seen,
    so it can follow up with read_section instead of assuming it has
    everything."""
    doc = store.resolve_doc(doc) or doc
    headings = store.headings_for_doc(doc)
    if not headings:
        return f"No sections found for document: {doc!r}"

    take = headings[: cfg.READ_DOCUMENT_MAX_SECTIONS]
    remaining = headings[cfg.READ_DOCUMENT_MAX_SECTIONS :]

    rows = []
    for h in take:
        section = store.get_section_text(doc, h.order_idx)
        if not section:
            continue
        text, truncated = _truncate(section.text, cfg.SECTION_TRUNCATE_CHARS)
        if truncated:
            text += f" ...[truncated — use read_section(doc={doc!r}, order_idx={h.order_idx}) for the rest]"
        rows.append({"title": section.title, "text": text})

    out = toon_table("sections", rows, ["title", "text"])
    if remaining:
        skipped_idx = ", ".join(str(h.order_idx) for h in remaining[:20])
        more = "..." if len(remaining) > 20 else ""
        out += (
            f"\n[NOTE: {len(remaining)} more section(s) in {doc!r} were NOT "
            f"included in this call (order_idx: {skipped_idx}{more}). "
            f"Call read_section(doc, order_idx) for any of those, or "
            f"search() with more specific keywords instead of pulling "
            f"the whole document.]"
        )
    return out


def search_documents(store: DocStore, query: str, limit: int | None = None) -> str:
    """Keyword search across all indexed sections — the CPU-only, no-ML
    'find what's relevant' step. Runs as plain SQL LIKE against SQLite
    (sub-millisecond on realistic indexes), so this is safe to call
    liberally without meaningfully loading the CPU. Returns short
    snippets only, never full section text — read_section is how the
    model gets the full text of a specific hit it decided it needs."""
    limit = limit or cfg.SEARCH_MAX_ROWS
    matches = store.search_sections(query, limit=limit)
    if not matches:
        # Deliberately NOT a TOON table here: an empty "matches[0]{...}:"
        # header reads too much like array-indexing syntax (matches[0])
        # to a model, which caused it to hallucinate a first-result
        # reference that didn't exist. Plain text has no bracket to
        # misparse.
        return (
            f"No matches found for query: {query!r} in any indexed DOCUMENT "
            "(PDF/Markdown/DOCX/TXT). This tool never looks at source code. "
            "If the query names a code file/folder from the CODE skeleton, "
            "stop calling document tools and use read_folder/expand_folder/"
            "grep/find_definition instead. Otherwise, try different or "
            "broader keywords."
        )
    rows = []
    for m in matches:
        snippet = m.text.replace("\n", " ").strip()
        if len(snippet) > cfg.SEARCH_SNIPPET_CHARS:
            snippet = snippet[: cfg.SEARCH_SNIPPET_CHARS] + "..."
        rows.append({"doc": m.doc, "order_idx": m.order_idx, "title": m.title, "snippet": snippet})
    return toon_table("matches", rows, ["doc", "order_idx", "title", "snippet"])
