"""
doc_extractors.py

"Not just PDF, any data." One extractor per format, all producing the same
shape — a flat list of Section dicts with a level, so any downstream code
(storage, cache, skeleton, expand) never has to know what format the
source was.

    Section = {"title": str, "level": int, "order_idx": int, "text": str}

level 1 = top-level heading (chapter), 2+ = nested (section/subsection).
Extractors that have no real heading structure (plain .txt) fall back to
one section per paragraph, all at level 1 — still hierarchical in shape,
just flat in practice, which is the honest answer for unstructured text.

Adding a new format = one function with this signature, registered in
EXTRACTOR_REGISTRY. Nothing else in the pipeline changes.
"""

from __future__ import annotations
import os
import re


def extract_pdf(path: str) -> list[dict]:
    from pypdf import PdfReader
    reader = PdfReader(path)

    outline_sections = _extract_pdf_outline(reader)
    if outline_sections:
        return outline_sections
    return _extract_pdf_by_page(reader)


def _extract_pdf_outline(reader) -> list[dict]:
    """Prefer the PDF's real bookmark/table-of-contents tree — this is
    what makes 'hierarchical' mean something for a textbook (chapter ->
    section), same role tree-sitter's AST plays for code."""
    try:
        outline = reader.outline
    except Exception:
        return []
    if not outline:
        return []

    flat: list[tuple[int, str, int]] = []  # (level, title, start_page)

    def walk(items, level):
        for item in items:
            if isinstance(item, list):
                walk(item, level + 1)
                continue
            try:
                page_idx = reader.get_destination_page_number(item)
            except Exception:
                page_idx = None
            flat.append((level, str(item.title).strip(), page_idx))

    walk(outline, 1)
    flat = [f for f in flat if f[2] is not None]
    if not flat:
        return []
    flat.sort(key=lambda x: x[2])

    total_pages = len(reader.pages)
    sections = []
    for i, (level, title, start_page) in enumerate(flat):
        end_page = flat[i + 1][2] if i + 1 < len(flat) else total_pages
        end_page = max(end_page, start_page + 1)
        text = "\n".join(
            (reader.pages[p].extract_text() or "") for p in range(start_page, min(end_page, total_pages))
        ).strip()
        sections.append({"title": title, "level": level, "order_idx": i, "text": text})
    return sections


def _extract_pdf_by_page(reader) -> list[dict]:
    """Fallback for PDFs with no embedded outline: one section per page.
    Still fully indexed and instantly retrievable — just no chapter
    grouping above the page level."""
    sections = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        sections.append({"title": f"Page {i + 1}", "level": 1, "order_idx": i, "text": text})
    return sections


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def extract_markdown(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    sections = []
    current_title, current_level = "Preamble", 1
    buf: list[str] = []
    order_idx = 0

    def flush():
        nonlocal order_idx
        text = "".join(buf).strip()
        if text:
            sections.append({"title": current_title, "level": current_level,
                              "order_idx": order_idx, "text": text})
            order_idx += 1

    for line in lines:
        m = _MD_HEADING_RE.match(line)
        if m:
            flush()
            buf = []
            current_level = len(m.group(1))
            current_title = m.group(2).strip()
        else:
            buf.append(line)
    flush()
    return sections


def extract_docx(path: str) -> list[dict]:
    import docx
    document = docx.Document(path)

    sections = []
    current_title, current_level = "Preamble", 1
    buf: list[str] = []
    order_idx = 0

    def flush():
        nonlocal order_idx
        text = "\n".join(buf).strip()
        if text:
            sections.append({"title": current_title, "level": current_level,
                              "order_idx": order_idx, "text": text})
            order_idx += 1

    for para in document.paragraphs:
        style = (para.style.name or "").lower()
        m = re.match(r"heading (\d)", style)
        if m:
            flush()
            buf = []
            current_level = int(m.group(1))
            current_title = para.text.strip() or current_title
        elif para.text.strip():
            buf.append(para.text)
    flush()
    return sections


_PARA_SPLIT_RE = re.compile(r"\n\s*\n")


def extract_plaintext(path: str) -> list[dict]:
    """Fallback for .txt and anything else that decodes as text: one
    section per paragraph (blank-line separated). No real hierarchy to
    find, so everything sits at level 1 — genuinely flat, not pretending
    otherwise."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    paras = [p.strip() for p in _PARA_SPLIT_RE.split(content) if p.strip()]
    sections = []
    for i, para in enumerate(paras):
        title = para.split("\n", 1)[0][:60] or f"Paragraph {i + 1}"
        sections.append({"title": title, "level": 1, "order_idx": i, "text": para})
    return sections


EXTRACTOR_REGISTRY = {
    ".pdf": extract_pdf,
    ".md": extract_markdown,
    ".markdown": extract_markdown,
    ".docx": extract_docx,
    ".txt": extract_plaintext,
}


def extractor_for(path: str):
    """Registered extractor for known extensions, plaintext fallback for
    anything else that can be decoded as text — this is the 'any data'
    guarantee. Truly binary files (images, archives) are skipped by the
    caller, not force-fed here."""
    ext = os.path.splitext(path)[1].lower()
    return EXTRACTOR_REGISTRY.get(ext, extract_plaintext)
