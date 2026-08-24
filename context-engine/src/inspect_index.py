"""
inspect_index.py

Browse what's actually sitting in the index after running demo_docs.py.
Read-only — never modifies the database.

Usage (run from src/, after demo_docs.py has indexed something):

    python inspect_index.py                       # skeleton: every doc + section count
    python inspect_index.py --doc "resume.pdf"     # heading tree for one document
    python inspect_index.py --doc "resume.pdf" --section 0   # full text of section 0
    python inspect_index.py --search "python"      # which sections mention "python"
"""

import argparse
import os
import tempfile

from doc_storage import DocStore
from doc_map import build_doc_skeleton, expand_document, read_section


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=os.path.join(tempfile.gettempdir(), "demo_docs.db"),
                         help="path to the index db (defaults to the one demo_docs.py writes)")
    parser.add_argument("--doc", help="show the heading tree for this document")
    parser.add_argument("--section", type=int, help="with --doc, show full text of this section index")
    parser.add_argument("--search", help="case-insensitive substring search across all section text")
    args = parser.parse_args()

    if not os.path.exists(args.db):
        print(f"No index found at {args.db} — run demo_docs.py first.")
        return

    store = DocStore(args.db)

    if args.search:
        needle = args.search.lower()
        rows = store.conn.execute(
            "SELECT doc, order_idx, title, text FROM sections"
        ).fetchall()
        hits = [(doc, idx, title, text) for doc, idx, title, text in rows if needle in text.lower()]
        print(f"{len(hits)} section(s) mention '{args.search}':\n")
        for doc, idx, title, text in hits:
            snippet_pos = text.lower().find(needle)
            start = max(0, snippet_pos - 40)
            snippet = text[start:snippet_pos + 60].replace("\n", " ")
            print(f"  [{doc}] section {idx} '{title}': ...{snippet}...")
        return

    if args.doc and args.section is not None:
        print(read_section(store, args.doc, args.section))
        return

    if args.doc:
        print(expand_document(store, args.doc))
        return

    print(build_doc_skeleton(store))


if __name__ == "__main__":
    main()