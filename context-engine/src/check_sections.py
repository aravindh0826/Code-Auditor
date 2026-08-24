"""
check_sections.py — run from context-engine/src:

    python check_sections.py

Lists every indexed document with its doc_type, size, and section count,
so you can see exactly which files came back with 0 sections and what
kind of file they are.
"""
import sys
sys.path.insert(0, ".")

from doc_storage import DocStore
import agent

store = DocStore(agent.DB_PATH)
rows = store.query(
    "SELECT d.path, d.doc_type, d.size, COALESCE(s.section_count, 0) "
    "FROM documents d LEFT JOIN doc_skeleton s ON s.doc = d.path "
    "ORDER BY COALESCE(s.section_count, 0) ASC, d.path"
)

print(f"{'sections':>8}  {'type':<6}  {'size':>8}  path")
zero_count = 0
for path, doc_type, size, count in rows:
    flag = "  <-- 0 sections" if count == 0 else ""
    if count == 0:
        zero_count += 1
    print(f"{count:>8}  {(doc_type or ''):<6}  {size:>8}  {path}{flag}")

print(f"\n{zero_count} of {len(rows)} document(s) have 0 sections.")
store.close()