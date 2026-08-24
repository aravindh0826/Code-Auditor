# What was wrong

**1. The "ait" folder** — `uploaded_docs/` (plus `docs_index.db` /
`code_index.db`) sit inside `src/`, right next to the source code, with
no exclusion from git/zips. Nothing ever clears them between sessions,
so every file you've *ever* uploaded through the GUI — on either
machine — stays there forever and keeps getting served as part of the
"current" knowledge base. When you zip/copy the project between your
two PCs, that accumulated upload history (including the old "ait" test
data) travels along with the code and reappears the moment the app
starts. It wasn't being re-extracted from anywhere new — it never
actually left.

**2. Vague/wrong answers on code questions** — the `search` tool only
ever queries the *document* index (PDF/Markdown/DOCX/TXT). It never
looks at code at all. Your `code-audit-samples` upload is 100% code
files, so `search` always came back "no matches," and the model then
thrashed between the wrong tools and guessed file paths before giving a
generic, ungrounded answer. There was also no tool for "give me an
overview of this whole code folder" — `expand_folder` only returns
function/class names (empty for small scripts), and `read_file` needs
an exact path the model doesn't have yet.

# What changed

- `agent.py` — new `read_folder` tool (real file content for a whole
  code folder in one call) + a rewritten system prompt that makes the
  model decide document-vs-code *before* picking a tool, instead of
  guessing and burning rounds on `search` for code.
- `repo_map.py` / `storage.py` — implementation of `read_folder`.
- `doc_map.py` — `search`'s "no matches" message now explicitly tells
  the model to check the CODE skeleton instead of retrying `search`.
- `storage.py` / `doc_storage.py` — new `clear_all()` on both stores.
- `web_app.py` — new `POST /api/reset` endpoint + a **"Clear workspace"**
  link in the sidebar (with a confirm dialog) that wipes everything —
  disk files and both indexes — in one click.

# How to apply

1. Close the app if it's running.
2. Copy these 7 files into your existing `src/` folder, overwriting the
   originals: `web_app.py`, `agent.py`, `repo_map.py`, `storage.py`,
   `doc_storage.py`, `doc_map.py`, `context_config.py`.
3. Restart the app (`python agent.py`).
4. Open the GUI and click **"Clear workspace"** in the sidebar once, to
   flush the old `ait` data and the stale index rows for good.
5. Re-upload just `code-audit-samples` and try your questions again.

# To stop this happening again between your two PCs

`uploaded_docs/`, `docs_index.db`, `code_index.db`, and `symbol_cache`
are *runtime data*, not source code. When you copy or zip the project
to move it or share it, exclude those — e.g. delete them first, or (if
you ever put this in git) add to `.gitignore`:

```
src/uploaded_docs/
src/docs_index.db
src/code_index.db
src/symbol_cache*
```

That way each machine starts with only the code, and its own uploads
stay local to it instead of following the project around.
