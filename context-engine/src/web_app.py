import json
import os
import queue
import shutil
import sys
import threading
import time
import uuid
import webbrowser

from flask import Flask, Response, jsonify, render_template_string, request
from openai import OpenAI



import agent
import index_my_docs
from cache import SymbolCache
from doc_indexer import index_documents
from doc_storage import DocStore
from storage import IndexStore
from indexer import index_repo

UPLOAD_ROOT = os.path.join(os.path.dirname(__file__), "uploaded_docs")
ARCHIVE_EXTS = {".zip", ".tar", ".gz", ".rar", ".7z"}

app = Flask(__name__)
_store: DocStore = None
_code_store: IndexStore = None
_cache: SymbolCache = None
_client: OpenAI = None
_verbose = True



_jobs: dict[str, "queue.Queue"] = {}
_jobs_lock = threading.Lock()


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            return None
        _client = OpenAI(api_key=api_key, base_url=agent.NIM_BASE_URL, timeout=180.0, max_retries=1)
    return _client


def _safe_dest(relpath: str) -> str | None:
    relpath = (relpath or "").replace("\\", "/")
    parts = [p for p in relpath.split("/") if p not in ("", ".", "..")]
    if not parts:
        return None
    return os.path.join(UPLOAD_ROOT, *parts)


def _cleanup_source_archives(norm_path: str) -> None:
    """The tree (and /api/entry) only ever sees the *extracted contents*
    of an archive, under uploaded_docs/_extracted/<stem>/... -- the raw
    .zip/.tar/.rar/.7z itself is filtered out before indexing, so it
    never appears as a node and never gets deleted when its extracted
    files are removed. That's the leak: the extracted copy disappears
    but the source archive stays on disk forever.

    Fix: whenever a delete leaves an _extracted/<stem> folder empty (or
    removes it entirely), also remove the matching source archive.
    Whenever the whole _extracted/ folder itself is deleted, every
    source archive is now an orphan, so remove all of them.
    """
    parts = [p for p in norm_path.split("/") if p]
    if not parts or parts[0] != "_extracted":
        return

    def _is_archive(fname: str) -> bool:
        return os.path.splitext(fname)[1].lower() in ARCHIVE_EXTS

    def _remove_archives(stem: str | None) -> None:
        """stem=None removes every archive found outside _extracted/."""
        for dirpath, dirnames, filenames in os.walk(UPLOAD_ROOT):
            if "_extracted" in dirpath.replace("\\", "/").split("/"):
                continue
            for fname in filenames:
                if not _is_archive(fname):
                    continue
                if stem is not None and os.path.splitext(fname)[0] != stem:
                    continue
                try:
                    os.remove(os.path.join(dirpath, fname))
                except OSError:
                    pass

    if len(parts) == 1:
        # "_extracted" folder itself was deleted -- nothing extracted
        # remains, so every source archive is now an orphan.
        _remove_archives(None)
        return

    stem = parts[1]
    stem_dir = os.path.join(UPLOAD_ROOT, "_extracted", stem)
    if os.path.isdir(stem_dir) and os.listdir(stem_dir):
        return  # other files from this archive are still extracted here

    if os.path.isdir(stem_dir):
        shutil.rmtree(stem_dir, ignore_errors=True)

    _remove_archives(stem)


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/api/docs")
def api_docs():
    rows = _store.all_doc_skeletons()
    return jsonify(docs=[{"name": d, "sections": c} for d, c in rows], total=len(rows))


@app.route("/api/tree")
def api_tree():
    """Nested folder/file tree of everything currently indexed, for the
    sidebar's expandable tree view. Built fresh on every call from
    `documents` + `doc_skeleton` (docs_index.db) AND `files`
    (code_index.db) -- cheap, all small SELECTs.

    Only merging the document store here used to mean a folder like
    src/ or config/ that has zero files matching the 5 registered
    document extensions (.pdf/.md/.markdown/.docx/.txt) -- i.e. anything
    only indexed by the CODE pipeline -- simply never appeared in this
    tree at all, even though it was fully indexed and answerable via
    the code tools (expand_folder/find_definition/grep). Folks reading
    the sidebar as "what did it actually see" had no way to tell the
    difference between "not indexed" and "indexed, just not as a
    document" -- so now both stores feed the same tree."""
    doc_rows = _store.query(
        "SELECT d.path, d.doc_type, d.size, COALESCE(s.section_count, 0) "
        "FROM documents d LEFT JOIN doc_skeleton s ON s.doc = d.path "
        "ORDER BY d.path"
    )
    code_rows = _code_store.all_files()

    root = {"name": "", "type": "folder", "children": {}}

    def _insert(path, doc_type, size, sections):
        parts = [p for p in path.replace("\\", "/").split("/") if p]
        node = root
        for i, part in enumerate(parts):
            if i == len(parts) - 1:
                # A path could in principle show up in both stores (rare,
                # but possible with CE_INDEX_ALL_AS_TEXT=1) -- last write
                # wins, and code rows are inserted second so a code file's
                # entry doesn't get shadowed by a stale document one.
                node["children"][part] = {
                    "name": part, "type": "file",
                    "doc_type": doc_type or "text", "size": size,
                    "sections": sections, "path": path,
                }
            else:
                node = node["children"].setdefault(
                    part, {"name": part, "type": "folder", "children": {}}
                )

    for path, doc_type, size, section_count in doc_rows:
        _insert(path, doc_type, size, section_count)
    for path, language, size in code_rows:
        _insert(path, language or "code", size, None)

    def serialize(node):
        if node["type"] == "file":
            return node
        children = [serialize(c) for c in node["children"].values()]
        children.sort(key=lambda c: (c["type"] != "folder", c["name"].lower()))
        return {"name": node["name"], "type": "folder", "children": children}

    return jsonify(tree=serialize(root)["children"])


@app.route("/api/doc_sections")
def api_doc_sections():
    doc = request.args.get("doc", "")
    if not doc:
        return jsonify(error="doc is required"), 400
    headings = _store.headings_for_doc(doc)
    return jsonify(sections=[
        {"title": h.title, "level": h.level, "order_idx": h.order_idx}
        for h in headings
    ])


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Saves the uploaded files/folder/archive immediately, then kicks off
    extraction + indexing in a background thread. Returns a job_id right
    away; the browser opens an SSE stream at /api/upload/events/<job_id>
    to watch each extraction/indexing step as it actually happens."""
    files = request.files.getlist("files")
    relpaths = request.form.getlist("relpaths")
    if not files:
        return jsonify(error="No files received."), 400

    saved_names = []
    for f, relpath in zip(files, relpaths):
        dest = _safe_dest(relpath or f.filename)
        if dest is None:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        f.save(dest)
        saved_names.append(relpath or f.filename)

    if not saved_names:
        return jsonify(error="No valid files in upload."), 400

    job_id = uuid.uuid4().hex
    q: "queue.Queue" = queue.Queue()
    with _jobs_lock:
        _jobs[job_id] = q

    has_archive = any(os.path.splitext(n)[1].lower() in ARCHIVE_EXTS for n in saved_names)

    def run_job():
        q.put({
            "stage": "upload", "phase": "saved", "count": len(saved_names),
            "has_archive": has_archive, "files": saved_names[:50],
        })
        try:
            def on_step(evt):
                q.put(evt)

            index_my_docs._extract_archives(
                UPLOAD_ROOT, on_step=on_step, store=_store, code_store=_code_store
            )
            stats = index_documents(UPLOAD_ROOT, _store, _cache, on_step=on_step)
            _store.commit()

            code_stats = index_repo(UPLOAD_ROOT, _code_store, _cache)
            _code_store.commit()
            q.put({
                "stage": "index_code",
                "files_seen": code_stats.files_seen,
                "parsed": code_stats.files_parsed,
                "from_cache": code_stats.files_from_cache,
            })

            q.put({
                "stage": "complete",
                "files_seen": stats.files_seen,
                "newly_extracted": stats.files_extracted,
                "from_cache": stats.files_from_cache,
                "skipped_unchanged": stats.files_skipped_stat + stats.files_skipped_hash,
                "skipped_not_document": stats.files_skipped_not_document,
                "unreadable": stats.files_unreadable,
                "errors": stats.errors[:10],
                "code_files_parsed": code_stats.files_parsed,
            })
        except Exception as e:
            q.put({"stage": "failed", "error": str(e)})

    threading.Thread(target=run_job, daemon=True).start()
    return jsonify(job_id=job_id)


@app.route("/api/upload/events/<job_id>")
def api_upload_events(job_id):
    q = _jobs.get(job_id)
    if q is None:
        return jsonify(error="Unknown or already-finished job."), 404

    def gen():
        while True:
            try:
                evt = q.get(timeout=25)
            except queue.Empty:
                yield "event: ping\ndata: {}\n\n"
                continue
            yield f"data: {json.dumps(evt)}\n\n"
            if evt.get("stage") in ("complete", "failed"):
                with _jobs_lock:
                    _jobs.pop(job_id, None)
                break

    return Response(
        gen(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/entry", methods=["DELETE"])
def api_delete_entry():
    """Removes a file or an entire folder -- from disk AND from BOTH
    indexes (documents/sections/doc_skeleton in docs_index.db, and
    files/symbols/folder_skeleton in code_index.db) -- so a deleted item
    disappears from the tree and anything the agent could still answer
    from, regardless of which pipeline originally indexed it."""
    data = request.get_json(force=True) or {}
    raw_path = (data.get("path") or "").strip()
    kind = (data.get("type") or "file").strip()
    if not raw_path:
        return jsonify(error="path is required"), 400

    dest = _safe_dest(raw_path)
    if dest is None:
        return jsonify(error="Invalid path."), 400

    norm_path = raw_path.replace("\\", "/").strip("/")

    try:
        if kind == "folder":
            if os.path.isdir(dest):
                shutil.rmtree(dest, ignore_errors=True)
            _store.delete_docs_with_prefix(norm_path)
            _code_store.delete_files_with_prefix(norm_path)
        else:
            if os.path.isfile(dest):
                os.remove(dest)
            _store.delete_doc(norm_path)
            _code_store.delete_file(norm_path)
        _cleanup_source_archives(norm_path)
        _store.commit()
        _code_store.commit()
    except Exception as e:
        return jsonify(error=str(e)), 500

    return jsonify(ok=True)


@app.route("/api/reset", methods=["POST"])
def api_reset():
    """Wipes the ENTIRE workspace: every file under uploaded_docs/ on
    disk, plus every row in both indexes (docs_index.db, code_index.db).

    Why this exists: uploaded_docs/ is a single persistent folder with
    no per-session isolation -- anything ever uploaded through the GUI
    stays there and keeps getting re-indexed/re-served on every future
    upload and every future question, forever, until it's deleted. If
    the project folder itself is ever zipped/copied to another machine
    (to move it, back it up, or hand it to someone for debugging), that
    accumulated upload history -- including old, unrelated test data --
    travels right along with the source code and silently becomes part
    of the "current" knowledge base again the moment the app starts on
    the new machine. This is a full reset: use it to guarantee you're
    starting from a genuinely empty index rather than deleting entries
    one at a time from the tree."""
    try:
        if os.path.isdir(UPLOAD_ROOT):
            for entry in os.listdir(UPLOAD_ROOT):
                p = os.path.join(UPLOAD_ROOT, entry)
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
        os.makedirs(UPLOAD_ROOT, exist_ok=True)
        _store.clear_all()
        _code_store.clear_all()
        _store.commit()
        _code_store.commit()
    except Exception as e:
        return jsonify(error=str(e)), 500
    return jsonify(ok=True)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(force=True) or {}
    question = (data.get("message") or "").strip()
    if not question:
        return jsonify(error="Empty message."), 400

    # The browser is the one place conversation state naturally lives here
    # (this process is stateless per request otherwise) -- it sends back
    # the prior turns it already rendered, and we forward just the plain
    # user/assistant text pairs into agent.ask(). Without this, every
    # message was answered with zero memory of anything asked before it
    # in the same chat, which is why a follow-up like "explain the whole
    # summary on what this does" had nothing to anchor "this" to.
    raw_history = data.get("history") or []
    history = [
        {"role": t.get("role"), "content": t.get("content")}
        for t in raw_history
        if isinstance(t, dict) and t.get("role") in ("user", "assistant") and t.get("content")
    ]

    client = _get_client()
    if client is None:
        return jsonify(error=(
            "NVIDIA_API_KEY is not set. Run: setx NVIDIA_API_KEY \"your-key-here\", "
            "then close this terminal, reopen it, and restart the app. "
            "Free key: https://build.nvidia.com"
        )), 400

    try:
        reply = agent.ask(client, _store, _code_store, question, verbose=_verbose, history=history)
    except Exception as e:
        return jsonify(error=str(e)), 500
    return jsonify(reply=reply)


def _open_browser(port: int):
    time.sleep(1)
    webbrowser.open(f"http://127.0.0.1:{port}")


def run_gui(verbose: bool = True, port: int = 8765):
    global _store, _code_store, _cache, _verbose
    _verbose = verbose
    os.makedirs(UPLOAD_ROOT, exist_ok=True)
    _store = DocStore(agent.DB_PATH)
    _code_store = IndexStore(agent.CODE_DB_PATH)
    _cache = SymbolCache(index_my_docs.CACHE_PATH)

    print(f"Starting GUI at http://127.0.0.1:{port} (Ctrl+C to stop)", file=sys.stderr)
    threading.Thread(target=_open_browser, args=(port,), daemon=True).start()
    try:
        app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)
    finally:
        _store.close()
        _code_store.close()
        _cache.close()

PAGE = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Context Engine</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700;9..144,800&family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
/* ============================================================
   TOKENS -- "The Reading Room": a card-catalog library, not a
   chat app. Deep pine ink + parchment cards + brass/teal/rose.
   ============================================================ */
:root {
  --ink: #0a0f1a;
  --ink-2: #0e1626;
  --panel: #111a2c;
  --panel-2: #16223a;
  --panel-3: #1c2c4a;
  --line: rgba(200,215,235,0.10);
  --line-hi: rgba(200,215,235,0.20);
  --paper: #eef1f7;
  --paper-2: #e1e6f0;
  --paper-dim: #c7d0e0;
  --text: #eaeef6;
  --text-dim: #92a0b8;
  --text-faint: #57647c;
  --gold: #3b7dde;
  --gold-hi: #5b97f2;
  --gold-ink: #071b36;
  --teal: #2f8fd1;
  --teal-hi: #5aabe0;
  --rose: #5b6ecf;
  --rose-hi: #7c8de0;
  --danger: #d9636b;
  --danger-hi: #ef7f86;
  --msg-bot-bg: #263a56;
  --msg-bot-bg-fold: #32496a;
  --msg-bot-border: rgba(210,222,240,0.14);
  --shadow-lg: 0 24px 48px -20px rgba(0,0,0,0.6);
  --shadow-md: 0 12px 26px -14px rgba(0,0,0,0.55);
  --shadow-sm: 0 4px 12px -6px rgba(0,0,0,0.45);
  --radius-lg: 22px;
  --radius: 16px;
  --radius-sm: 11px;
  --ease: cubic-bezier(0.16, 1, 0.3, 1);
  --ease-pop: cubic-bezier(0.34, 1.56, 0.64, 1);
  --font-display: 'Fraunces', Georgia, serif;
  --font-body: 'Inter', -apple-system, sans-serif;
  --font-mono: 'JetBrains Mono', ui-monospace, monospace;
}
* { box-sizing: border-box; }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.001ms !important; animation-iteration-count: 1 !important; transition-duration: 0.001ms !important; }
}
::selection { background: var(--gold); color: var(--gold-ink); }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(59,125,222,0.30); border-radius: 8px; border: 2px solid transparent; background-clip: padding-box; }
::-webkit-scrollbar-thumb:hover { background: rgba(59,125,222,0.55); background-clip: padding-box; }

html, body { height: 100%; }
body {
  margin: 0; font-family: var(--font-body);
  background: var(--ink); color: var(--text);
  height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  font-size: 14px;
}
.mono { font-family: var(--font-mono); }
button, input, textarea { font-family: inherit; }
:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; border-radius: 4px; }

/* faint paper-grain / vignette wash instead of neon blobs */
#ambient {
  position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden;
  background:
    radial-gradient(900px 600px at 8% -8%, rgba(59,125,222,0.09), transparent 60%),
    radial-gradient(700px 520px at 100% 6%, rgba(47,143,209,0.07), transparent 55%),
    radial-gradient(1000px 700px at 50% 120%, rgba(91,110,207,0.05), transparent 60%),
    var(--ink);
}
#ambient::after {
  content: ''; position: absolute; inset: 0; opacity: 0.5;
  background-image: repeating-linear-gradient(0deg, rgba(255,255,255,0.012) 0px, rgba(255,255,255,0.012) 1px, transparent 1px, transparent 3px);
}

/* ================= header: the plaque ================= */
header {
  position: relative; z-index: 5; flex-shrink: 0;
  padding: 12px 24px; display: flex; justify-content: space-between; align-items: center;
  background: linear-gradient(180deg, var(--panel-2), var(--panel));
  border-bottom: 1px solid var(--line-hi);
  box-shadow: var(--shadow-sm);
  animation: dropIn 0.5s var(--ease-pop) both;
}
@keyframes dropIn { from { opacity: 0; transform: translateY(-14px); } to { opacity: 1; transform: translateY(0); } }
.brand { display: flex; align-items: center; gap: 12px; }
.seal {
  width: 40px; height: 40px; border-radius: 50%; flex-shrink: 0;
  background: radial-gradient(circle at 32% 28%, var(--gold-hi), var(--gold) 60%, #1a3c73 100%);
  display: flex; align-items: center; justify-content: center; color: var(--gold-ink);
  box-shadow: 0 3px 0 #14356b, var(--shadow-sm);
  border: 1px solid rgba(255,255,255,0.25);
  transition: transform 0.35s var(--ease-pop);
}
.seal svg { width: 20px; height: 20px; }
.brand:hover .seal { transform: rotate(-8deg) scale(1.06); }
.brand-text h1 {
  font-family: var(--font-display); font-size: 19px; margin: 0; font-weight: 700;
  letter-spacing: 0.2px; color: var(--text);
}
.brand-text .tag { font-size: 10.5px; color: var(--text-faint); font-weight: 500; letter-spacing: 0.5px; text-transform: uppercase; margin-top: 1px; }
.head-right { display: flex; align-items: center; gap: 10px; }
.stamp {
  font-family: var(--font-mono); font-size: 11px; color: var(--ink);
  padding: 7px 14px 7px 12px; border-radius: 999px; background: var(--paper);
  border: 1px solid var(--paper-dim);
  display: flex; align-items: center; gap: 7px; font-weight: 600;
  box-shadow: var(--shadow-sm);
  transition: transform 0.25s var(--ease-pop);
}
.stamp:hover { transform: translateY(-2px) rotate(-1deg); }
.stamp .pulse { width: 7px; height: 7px; border-radius: 50%; background: var(--teal); box-shadow: 0 0 0 0 rgba(47,143,209,0.6); animation: livePulse 2s ease-out infinite; flex-shrink: 0; }
@keyframes livePulse { 0% { box-shadow: 0 0 0 0 rgba(47,143,209,0.55); } 70% { box-shadow: 0 0 0 7px rgba(47,143,209,0); } 100% { box-shadow: 0 0 0 0 rgba(47,143,209,0); } }
.stamp b { color: var(--rose); font-weight: 800; }

#layout { position: relative; z-index: 1; flex: 1; display: flex; min-height: 0; }

/* ================= sidebar: the card catalog ================= */
/* FIX for the "can't scroll to tree" bug: the whole sidebar is ONE
   scroll region (min-height:0 all the way down the flex chain, single
   overflow-y:auto owner) instead of nested scroll boxes fighting each
   other for space -- so no matter how tall the live-progress ticket
   gets, you can always keep scrolling down to reach the tree. */
#sidebar {
  width: 336px; flex-shrink: 0; display: flex; flex-direction: column; min-height: 0;
  background: var(--panel); border-right: 1px solid var(--line-hi);
  overflow-y: auto; overflow-x: hidden;
  animation: slideInLeft 0.5s 0.05s var(--ease-pop) both;
}
@keyframes slideInLeft { from { opacity: 0; transform: translateX(-16px); } to { opacity: 1; transform: translateX(0); } }
.sb-section { padding: 16px 16px 0 16px; flex-shrink: 0; }
.sb-title {
  font-family: var(--font-display); font-size: 13px; font-weight: 700;
  color: var(--gold-hi); margin: 2px 0 10px 2px; display: flex; align-items: center; gap: 7px;
  letter-spacing: 0.2px;
}
.sb-title .dim { color: var(--text-faint); font-weight: 500; font-family: var(--font-mono); margin-left: auto; font-size: 10.5px; }
.sb-title svg { width: 15px; height: 15px; flex-shrink: 0; opacity: 0.9; }

#dropzone {
  border: 2px dashed var(--paper-dim); border-radius: var(--radius-lg); padding: 22px 14px;
  text-align: center; cursor: pointer; transition: transform 0.3s var(--ease-pop), border-color 0.25s, background 0.25s;
  background: var(--panel-2); position: relative; overflow: hidden;
}
#dropzone:hover { border-color: var(--gold); transform: translateY(-2px); background: var(--panel-3); }
#dropzone.drag { border-color: var(--teal); background: rgba(47,143,209,0.10); transform: scale(1.02) rotate(-0.3deg); }
#dropzone .dz-icon {
  margin: 0 auto 10px auto; position: relative; z-index: 1;
  display: flex; width: 46px; height: 46px; border-radius: 50%; align-items: center; justify-content: center;
  background: var(--paper); color: var(--ink); box-shadow: var(--shadow-sm);
  animation: bob 3.4s ease-in-out infinite;
}
.dz-icon svg { width: 20px; height: 20px; }
@keyframes bob { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-4px); } }
#dropzone .dz-text { position: relative; z-index: 1; font-family: var(--font-display); font-size: 14px; font-weight: 600; color: var(--text); }
#dropzone .dz-sub { position: relative; z-index: 1; font-size: 11px; color: var(--text-faint); margin-top: 5px; line-height: 1.6; font-family: var(--font-mono); }

.dz-buttons { display: flex; gap: 7px; margin-top: 14px; position: relative; z-index: 1; }
.dz-btn {
  flex: 1; border: none; color: var(--ink); font-size: 11px; font-weight: 700; padding: 10px 4px; border-radius: 999px;
  cursor: pointer; transition: transform 0.18s var(--ease-pop), filter 0.18s, box-shadow 0.18s;
  display: flex; flex-direction: column; align-items: center; gap: 5px; letter-spacing: 0.2px;
  box-shadow: 0 3px 0 rgba(0,0,0,0.28), var(--shadow-sm);
}
.dz-btn svg { width: 15px; height: 15px; }
.dz-btn.c-teal { background: linear-gradient(160deg, var(--teal-hi), var(--teal)); }
.dz-btn.c-gold { background: linear-gradient(160deg, var(--gold-hi), var(--gold)); }
.dz-btn.c-rose { background: linear-gradient(160deg, var(--rose-hi), var(--rose)); }
.dz-btn:hover { transform: translateY(-3px); filter: brightness(1.06); }
.dz-btn:active { transform: translateY(1px) scale(0.96); box-shadow: 0 1px 0 rgba(0,0,0,0.28); }

/* ---------------- progress: the receipt ticket ---------------- */
#progressWrap { padding: 12px 16px 0 16px; display: none; flex-shrink: 0; }
#progressWrap.show { display: block; animation: slideDown 0.35s var(--ease-pop); }
@keyframes slideDown { from { opacity: 0; transform: translateY(-8px); } to { opacity: 1; transform: translateY(0); } }
#progressCard {
  background: var(--paper); color: var(--ink); border-radius: 4px;
  padding: 14px 15px 16px 15px; position: relative;
  box-shadow: var(--shadow-md);
  font-family: var(--font-mono);
}
#progressCard::before, #progressCard::after {
  content: ''; position: absolute; left: 0; right: 0; height: 9px;
  background-image: radial-gradient(circle, var(--panel) 3.5px, transparent 3.6px);
  background-size: 14px 14px; background-position: -2px center;
}
#progressCard::before { top: -5px; }
#progressCard::after { bottom: -5px; }
.pg-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 9px; padding-bottom: 8px; border-bottom: 1px dashed var(--paper-dim); }
.pg-head span.lbl { font-size: 10.5px; font-weight: 700; color: var(--ink); letter-spacing: 0.6px; text-transform: uppercase; display: flex; align-items: center; gap: 6px; }
.pg-head button {
  background: none; border: none; color: var(--ink); cursor: pointer; opacity: 0.55;
  line-height: 1; padding: 2px 4px; transition: opacity 0.2s, transform 0.2s; border-radius: 6px;
}
.pg-head button:hover { opacity: 1; color: var(--danger); transform: rotate(90deg); }
.pg-head button svg { width: 13px; height: 13px; }
.pg-step {
  display: flex; align-items: flex-start; gap: 8px; font-size: 11.5px;
  padding: 3px 0; opacity: 0; animation: stepIn 0.3s var(--ease-pop) forwards;
  color: #16233a; line-height: 1.6;
}
.pg-step .icon { flex-shrink: 0; width: 13px; text-align: center; margin-top: 3px; }
.pg-step.ok .icon { color: #1f6fa8; }
.pg-step.err .icon { color: var(--danger); }
.pg-step.warn .icon { color: #a97a1f; }
.pg-step .txt b { color: var(--ink); font-weight: 700; }
.pg-group {
  font-size: 9.5px; text-transform: uppercase; letter-spacing: 1px; font-weight: 800; color: #2b4c7a;
  margin: 10px 0 3px 0;
}
.spin {
  display: inline-block; width: 9px; height: 9px; border-radius: 50%;
  border: 2px solid rgba(20,35,55,0.15); border-top-color: #1f6fa8; animation: spin 0.8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes stepIn { from { opacity: 0; transform: translateX(-4px);} to { opacity: 1; transform: translateX(0);} }

/* ---------------- the stacks (file tree) ---------------- */
#treeSection { padding-bottom: 18px; }
.search-wrap { position: relative; margin: 4px 12px 10px 12px; }
.search-wrap svg { position: absolute; left: 12px; top: 50%; transform: translateY(-50%); width: 13px; height: 13px; color: var(--text-faint); pointer-events: none; }
#treeSearch {
  width: 100%; background: var(--panel-2); border: 1px solid var(--line); border-radius: 999px;
  padding: 8px 12px 8px 32px; color: var(--text); font-size: 12px;
  transition: border-color 0.25s, box-shadow 0.25s, background 0.25s;
}
#treeSearch::placeholder { color: var(--text-faint); }
#treeSearch:focus { outline: none; border-color: var(--gold); background: var(--panel-3); box-shadow: 0 0 0 3px rgba(59,125,222,0.14); }
#treeRoot { padding: 0 8px; }

.tnode { user-select: none; }

/* folders styled like manila tab dividers */
.trow.is-folder {
  display: flex; align-items: center; gap: 8px; padding: 8px 10px; margin: 3px 0;
  cursor: pointer; font-size: 12.5px; color: var(--text-dim); position: relative;
  background: var(--panel-2); border: 1px solid var(--line);
  border-radius: 0 10px 10px 10px;
  transition: background 0.2s, transform 0.15s var(--ease-pop), border-color 0.2s;
}
.trow.is-folder::before {
  content: ''; position: absolute; left: 10px; top: -7px; width: 34px; height: 8px;
  background: var(--panel-2); border: 1px solid var(--line); border-bottom: none;
  border-radius: 5px 5px 0 0; transition: background 0.2s, border-color 0.2s;
}
.trow.is-folder:hover { background: var(--panel-3); color: var(--text); border-color: var(--line-hi); transform: translateX(2px); }
.trow.is-folder:hover::before { background: var(--panel-3); border-color: var(--line-hi); }
.trow .chev { width: 12px; flex-shrink: 0; display: flex; align-items: center; justify-content: center; transition: transform 0.25s var(--ease-pop); color: var(--gold); }
.trow .chev svg { width: 10px; height: 10px; }
.trow .chev.open { transform: rotate(90deg); }
.trow .name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; }
.trow.is-folder .name { font-family: var(--font-display); font-weight: 600; color: var(--text); }
.trow .count-badge {
  font-family: var(--font-mono); font-size: 9.5px; color: var(--gold-hi); background: rgba(59,125,222,0.12);
  border: 1px solid rgba(59,125,222,0.28);
  padding: 2px 7px; border-radius: 10px; flex-shrink: 0;
}

/* files styled like index cards with a punch-hole + call-number badge */
.trow.is-file {
  display: flex; align-items: center; gap: 9px; padding: 8px 10px 8px 6px; margin: 3px 0 3px 6px;
  cursor: pointer; font-size: 12px; color: var(--text-dim); position: relative;
  background: var(--paper); border: 1px solid var(--paper-dim);
  border-radius: 5px;
  transition: transform 0.16s var(--ease-pop), box-shadow 0.16s, border-color 0.16s;
  box-shadow: 0 1px 0 rgba(0,0,0,0.2);
}
.trow.is-file:hover { transform: translateX(3px) rotate(-0.4deg); box-shadow: var(--shadow-sm); border-color: var(--gold); }
.trow .hole { width: 8px; height: 8px; border-radius: 50%; background: var(--panel); flex-shrink: 0; box-shadow: inset 0 1px 2px rgba(0,0,0,0.4); }
.trow.is-file .name { color: var(--ink); font-weight: 600; }
.callno {
  font-family: var(--font-mono); font-size: 9px; font-weight: 700; color: var(--gold-ink);
  background: rgba(7,27,54,0.10); border: 1px solid rgba(7,27,54,0.2);
  padding: 2px 7px; border-radius: 4px; flex-shrink: 0; letter-spacing: 0.3px;
}

.row-actions {
  display: flex; align-items: center; gap: 2px; opacity: 0; transform: translateX(4px);
  transition: opacity 0.18s, transform 0.18s var(--ease-pop); flex-shrink: 0;
}
.trow:hover .row-actions { opacity: 1; transform: translateX(0); }
.row-del {
  width: 22px; height: 22px; border-radius: 6px; border: none; background: transparent;
  color: var(--text-faint); cursor: pointer; display: flex; align-items: center; justify-content: center;
  transition: background 0.18s, color 0.18s, transform 0.15s var(--ease-pop);
}
.trow.is-file .row-del { color: #2b4c7a; }
.row-del svg { width: 13px; height: 13px; }
.row-del:hover { background: rgba(217,99,107,0.16); color: var(--danger); transform: scale(1.12) rotate(-6deg); }
.row-del:active { transform: scale(0.9); }

.children { margin-left: 15px; padding-left: 6px; }
.children.collapsed { display: none; }
.sections { margin-left: 22px; padding: 2px 0 4px 12px; border-left: 1px dashed var(--line-hi); }
.sec-row {
  font-size: 11px; color: var(--text-faint); padding: 3px 4px; display: flex; gap: 6px;
  align-items: baseline; animation: stepIn 0.25s var(--ease-pop);
}
.sec-row .dot { color: var(--teal); flex-shrink: 0; }
.tree-empty { color: var(--text-faint); font-size: 12px; padding: 34px 14px; text-align: center; line-height: 1.8; }
.tree-empty svg { width: 30px; height: 30px; display: block; margin: 0 auto 10px auto; opacity: 0.5; }

/* ================= main / reading desk ================= */
#main { flex: 1; display: flex; flex-direction: column; min-width: 0; position: relative; overflow: hidden; }
#spotlight {
  position: absolute; inset: 0; z-index: 0; pointer-events: none;
  background: radial-gradient(620px circle at var(--mx, 50%) var(--my, 30%), rgba(59,125,222,0.05), transparent 62%);
  transition: opacity 0.3s;
}
#chat { position: relative; z-index: 2; flex: 1; overflow-y: auto; padding: 32px 44px; display: flex; flex-direction: column; gap: 18px; }

.msg-row { display: flex; gap: 10px; max-width: 72%; animation: msgIn 0.4s var(--ease-pop); }
@keyframes msgIn { from { opacity: 0; transform: translateY(10px) scale(0.98); } to { opacity: 1; transform: translateY(0) scale(1); } }
.msg-row.user { align-self: flex-end; flex-direction: row-reverse; }
.msg-row.bot { align-self: flex-start; }
.avatar {
  width: 30px; height: 30px; border-radius: 50%; flex-shrink: 0; margin-top: 2px;
  display: flex; align-items: center; justify-content: center;
}
.avatar svg { width: 15px; height: 15px; }
.avatar.bot-av { background: radial-gradient(circle at 32% 28%, var(--gold-hi), var(--gold)); color: var(--gold-ink); box-shadow: 0 3px 0 #14356b; }
.avatar.user-av { background: var(--panel-3); border: 1px solid var(--line-hi); color: var(--teal-hi); }

.msg {
  padding: 12px 16px; line-height: 1.65; white-space: pre-wrap;
  font-size: 14px; position: relative; box-shadow: var(--shadow-sm);
}
/* bot = a dog-eared index card pulled from the stacks -- a muted slate
   card rather than a bright white one, so it reads as calm reference
   material instead of glare, while still standing out from --ink. */
.msg-row.bot .msg {
  background: var(--msg-bot-bg); color: var(--text); border-radius: 3px 14px 14px 14px;
  border: 1px solid var(--msg-bot-border);
}
.msg-row.bot .msg::after {
  content: ''; position: absolute; top: 0; right: 0; width: 0; height: 0;
  border-style: solid; border-width: 0 16px 16px 0;
  border-color: transparent var(--msg-bot-bg-fold) transparent transparent;
  border-top-right-radius: 3px;
}
/* user = a tilted sticky note */
.msg-row.user .msg {
  background: linear-gradient(160deg, var(--rose-hi), var(--rose)); color: #0d1730;
  border-radius: 14px 3px 14px 14px; transform: rotate(-0.6deg);
  font-weight: 500;
}
.msg-row.sys { align-self: center; max-width: 90%; }
.msg-row.sys .msg { background: transparent; box-shadow: none; color: var(--text-faint); font-size: 12px; text-align: center; padding: 4px; }
.msg-row.err .msg { background: #3a1418; border: 1px solid rgba(217,99,107,0.4); color: var(--rose-hi); }
.msg-row.err .msg::before {
  content: 'Notice'; display: block; font-family: var(--font-mono); font-size: 9.5px; text-transform: uppercase; letter-spacing: 1px;
  color: var(--danger-hi); font-weight: 700; margin-bottom: 5px;
}
.msg-row.err .msg::after { display: none; }
.msg-text.writing::after { content: '\\258c'; opacity: 1; animation: caretBlink 0.9s steps(1) infinite; color: var(--teal); margin-left: 1px; }
@keyframes caretBlink { 50% { opacity: 0; } }

#welcome { position: relative; z-index: 2; flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; color: var(--text-dim); gap: 15px; padding: 20px; }
#welcome .w-mark {
  width: 64px; height: 64px; border-radius: 50%;
  background: radial-gradient(circle at 32% 28%, var(--gold-hi), var(--gold));
  display: flex; align-items: center; justify-content: center; color: var(--gold-ink);
  box-shadow: 0 5px 0 #14356b, var(--shadow-lg);
  animation: stampIn 0.6s var(--ease-pop) both;
}
#welcome .w-mark svg { width: 28px; height: 28px; }
@keyframes stampIn { 0% { opacity: 0; transform: scale(2) rotate(14deg); } 60% { opacity: 1; transform: scale(0.94) rotate(-4deg); } 100% { transform: scale(1) rotate(-4deg); } }
#welcome h2 { font-family: var(--font-display); font-weight: 700; color: var(--text); font-size: 22px; margin: 0; letter-spacing: 0.1px; }
#welcome p { font-size: 13.5px; max-width: 420px; margin: 0; line-height: 1.75; color: var(--text-dim); }
.chips { display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; margin-top: 6px; max-width: 480px; }
.chip {
  background: var(--panel-2); border: 1px solid var(--line-hi); color: var(--text-dim);
  font-size: 11.5px; padding: 8px 14px; border-radius: 999px; cursor: pointer;
  transition: transform 0.2s var(--ease-pop), border-color 0.2s, color 0.2s, background 0.2s;
  font-family: var(--font-mono);
}
.chip:hover { border-color: var(--teal); color: var(--text); background: rgba(47,143,209,0.10); transform: translateY(-2px) rotate(-1deg); }

#inputBar { position: relative; z-index: 2; padding: 14px 32px 24px 32px; display: flex; align-items: flex-end; gap: 12px; flex-shrink: 0; }
#textInput {
  flex: 1; resize: none; background: var(--panel-2); border: 1px solid var(--line-hi);
  border-radius: 20px; padding: 14px 20px; color: var(--text); font-size: 14px; max-height: 140px;
  box-shadow: var(--shadow-sm);
  transition: border-color 0.25s, box-shadow 0.25s, background 0.25s;
}
#textInput::placeholder { color: var(--text-faint); }
#textInput:focus { outline: none; border-color: var(--gold); background: var(--panel-3); box-shadow: 0 0 0 3px rgba(59,125,222,0.14); }
#sendBtn {
  background: radial-gradient(circle at 32% 28%, var(--gold-hi), var(--gold));
  border: none; color: var(--gold-ink); border-radius: 50%; width: 52px; height: 52px; flex-shrink: 0;
  cursor: pointer; transition: transform 0.2s var(--ease-pop), box-shadow 0.2s;
  box-shadow: 0 4px 0 #14356b, var(--shadow-md);
  display: flex; align-items: center; justify-content: center;
}
#sendBtn svg { width: 19px; height: 19px; }
#sendBtn:hover { transform: translateY(-2px) scale(1.05); }
#sendBtn:active, #sendBtn.stamped { transform: translateY(2px) scale(0.92); box-shadow: 0 1px 0 #14356b; }
#sendBtn:disabled { opacity: 0.4; cursor: default; transform: none; box-shadow: none; }
.typing-msg { display: flex; align-items: center; gap: 4px; padding: 15px 17px !important; }
.typing-msg span { display: inline-block; width: 6px; height: 6px; background: var(--gold); border-radius: 50%; animation: dotBounce 1.2s ease-in-out infinite; }
.typing-msg span:nth-child(2) { animation-delay: 0.15s; }
.typing-msg span:nth-child(3) { animation-delay: 0.3s; }
@keyframes dotBounce { 0%, 80%, 100% { opacity: 0.3; transform: scale(0.7) translateY(0); } 40% { opacity: 1; transform: scale(1) translateY(-2px); } }

/* ================= modal: the due-date card ================= */
#modalOverlay {
  position: fixed; inset: 0; z-index: 50; display: none; align-items: center; justify-content: center;
  background: rgba(5,10,8,0.62); backdrop-filter: blur(4px);
}
#modalOverlay.show { display: flex; animation: fadeIn 0.2s var(--ease); }
@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
.modal-card {
  width: 350px; background: var(--paper); color: var(--ink); border-radius: 6px;
  padding: 22px; box-shadow: var(--shadow-lg);
  animation: modalPop 0.28s var(--ease-pop);
  border: 1px solid var(--paper-dim);
  position: relative;
}
.modal-card::before {
  content: ''; position: absolute; top: 0; left: 24px; width: 40px; height: 14px;
  background: rgba(217,99,107,0.85); border-radius: 0 0 3px 3px;
  transform: rotate(-3deg); box-shadow: 0 2px 4px rgba(0,0,0,0.3);
}
@keyframes modalPop { from { opacity: 0; transform: scale(0.92) translateY(8px) rotate(-1deg); } to { opacity: 1; transform: scale(1) translateY(0) rotate(0); } }
.modal-icon {
  width: 44px; height: 44px; border-radius: 50%; background: rgba(217,99,107,0.14); color: var(--danger);
  display: flex; align-items: center; justify-content: center; margin-bottom: 12px;
}
.modal-icon svg { width: 20px; height: 20px; }
.modal-card h3 { margin: 0 0 6px 0; font-family: var(--font-display); font-size: 17px; font-weight: 700; color: var(--ink); }
.modal-card p { margin: 0 0 20px 0; font-size: 12.5px; color: #3a4658; line-height: 1.65; }
.modal-card p b { color: var(--ink); }
.modal-actions { display: flex; gap: 8px; justify-content: flex-end; }
.btn {
  padding: 9px 17px; border-radius: 999px; border: 1px solid var(--paper-dim); background: transparent;
  color: #3a4658; font-size: 12.5px; font-weight: 700; cursor: pointer; transition: all 0.18s var(--ease-pop);
}
.btn:hover { transform: translateY(-1px); color: var(--ink); border-color: var(--ink); }
.btn.danger { background: linear-gradient(160deg, var(--danger-hi), var(--danger)); border: none; color: #3a1013; box-shadow: 0 3px 0 #8f2b30; }
.btn.danger:hover { transform: translateY(-2px); }
.btn.danger:active { transform: translateY(1px); box-shadow: 0 1px 0 #8f2b30; }

/* ================= toasts: ticket stubs ================= */
#toastWrap { position: fixed; bottom: 20px; right: 20px; z-index: 60; display: flex; flex-direction: column; gap: 8px; align-items: flex-end; }
.toast {
  background: var(--paper); border-left: 4px solid var(--teal);
  color: var(--ink); font-size: 12.5px; padding: 12px 16px; border-radius: 4px; max-width: 300px;
  box-shadow: var(--shadow-md); animation: toastIn 0.3s var(--ease-pop);
  display: flex; align-items: center; gap: 9px; font-family: var(--font-mono);
}
.toast svg { width: 15px; height: 15px; flex-shrink: 0; }
.toast.ok { border-left-color: var(--teal); }
.toast.ok svg { color: #1f6fa8; }
.toast.err { border-left-color: var(--danger); }
.toast.err svg { color: var(--danger); }
.toast.leaving { animation: toastOut 0.25s var(--ease) forwards; }
@keyframes toastIn { from { opacity: 0; transform: translateX(24px) scale(0.95) rotate(2deg); } to { opacity: 1; transform: translateX(0) scale(1) rotate(0); } }
@keyframes toastOut { to { opacity: 0; transform: translateX(24px) scale(0.95); } }

/* ================= splash: the audit boot screen ================= */
#splash {
  position: fixed; inset: 0; z-index: 999;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 22px;
  background:
    radial-gradient(900px 600px at 50% 30%, rgba(59,125,222,0.14), transparent 60%),
    var(--ink);
  overflow: hidden; cursor: pointer;
  clip-path: circle(150% at var(--cx, 50%) var(--cy, 50%));
  transition: clip-path 0.9s cubic-bezier(0.65, 0, 0.35, 1);
}
#splash.exiting { clip-path: circle(0% at var(--cx, 50%) var(--cy, 50%)); }
#splash.hidden { display: none; }
#splash::before {
  content: ''; position: absolute; inset: 0; opacity: 0.55; pointer-events: none;
  background-image:
    linear-gradient(rgba(200,215,235,0.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(200,215,235,0.05) 1px, transparent 1px);
  background-size: 42px 42px;
  mask-image: radial-gradient(circle at 50% 40%, #000 0%, transparent 72%);
}
.scanline {
  position: absolute; left: 0; right: 0; height: 120px; pointer-events: none;
  background: linear-gradient(180deg, transparent, rgba(91,151,242,0.20), transparent);
  animation: scanSweep 3.2s ease-in-out infinite;
}
@keyframes scanSweep { 0% { top: -20%; } 50% { top: 100%; } 100% { top: -20%; } }

.splash-mark {
  width: 92px; height: 92px; position: relative; z-index: 2;
  animation: markFloat 3.6s ease-in-out infinite;
}
@keyframes markFloat { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-7px); } }
.splash-mark svg { width: 100%; height: 100%; overflow: visible; }
.splash-mark .ring { fill: none; stroke: var(--gold); stroke-width: 1.6; stroke-linecap: round;
  stroke-dasharray: 300; stroke-dashoffset: 300; animation: drawRing 1.6s var(--ease) 0.15s forwards; }
.splash-mark .glass { fill: none; stroke: var(--gold-hi); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round;
  stroke-dasharray: 90; stroke-dashoffset: 90; animation: drawRing 0.9s var(--ease) 1.0s forwards; }
.splash-mark .brackets { fill: none; stroke: var(--teal-hi); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round;
  animation: drawRing 0.7s var(--ease) forwards, fadeInBrackets 0.1s ease forwards;
  stroke-dasharray: 60; stroke-dashoffset: 60; opacity: 0; animation-delay: 1.5s, 1.5s; }
@keyframes drawRing { to { stroke-dashoffset: 0; } }
@keyframes fadeInBrackets { to { opacity: 1; } }
.splash-mark .pulse-dot { fill: var(--danger); opacity: 0; animation: dotAppear 0.4s ease 2.1s forwards, dotPulse 1.6s ease-in-out 2.5s infinite; }
@keyframes dotAppear { to { opacity: 1; } }
@keyframes dotPulse { 0%, 100% { r: 3.2; opacity: 1; } 50% { r: 4.4; opacity: 0.6; } }

.splash-title { position: relative; z-index: 2; display: flex; font-family: var(--font-display); font-weight: 700;
  font-size: 42px; letter-spacing: 0.5px; color: var(--text); }
.splash-title .letter { display: inline-block; opacity: 0; transform: translateY(18px) rotate(3deg);
  animation: letterUp 0.55s var(--ease-pop) forwards; }
.splash-title .dash { color: var(--gold-hi); margin: 0 2px; }
@keyframes letterUp { to { opacity: 1; transform: translateY(0) rotate(0); } }

.splash-tag { position: relative; z-index: 2; font-family: var(--font-mono); font-size: 12px; letter-spacing: 1.5px;
  text-transform: uppercase; color: var(--text-faint); opacity: 0; animation: fadeUp 0.6s var(--ease) 1.9s forwards; }
@keyframes fadeUp { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }

.splash-console { position: relative; z-index: 2; width: 300px; margin-top: 6px; opacity: 0;
  animation: fadeUp 0.5s var(--ease) 2.15s forwards; }
.splash-status { font-family: var(--font-mono); font-size: 11px; color: var(--teal-hi); text-align: center; height: 16px;
  margin-bottom: 9px; }
.splash-bar-track { width: 100%; height: 5px; border-radius: 999px; background: var(--panel-2); border: 1px solid var(--line-hi); overflow: hidden; }
.splash-bar-fill { height: 100%; width: 0%; border-radius: 999px;
  background: linear-gradient(90deg, var(--gold), var(--teal-hi)); transition: width 0.35s var(--ease); }
.splash-pct { text-align: center; font-family: var(--font-mono); font-size: 10.5px; color: var(--text-faint); margin-top: 7px; letter-spacing: 0.5px; }

.splash-enter {
  position: relative; z-index: 2; margin-top: 10px; padding: 12px 26px; border-radius: 999px;
  background: var(--panel-2); border: 1px solid var(--line-hi); color: var(--text);
  font-family: var(--font-mono); font-size: 12px; letter-spacing: 1px; text-transform: uppercase;
  cursor: pointer; opacity: 0; pointer-events: none; transform: translateY(8px) scale(0.95);
  transition: transform 0.2s var(--ease-pop), border-color 0.2s, background 0.2s, box-shadow 0.2s;
  display: flex; align-items: center; gap: 8px;
}
.splash-enter.ready { opacity: 1; pointer-events: auto; animation: enterPop 0.5s var(--ease-pop) forwards; }
@keyframes enterPop { from { opacity: 0; transform: translateY(8px) scale(0.9); } to { opacity: 1; transform: translateY(0) scale(1); } }
.splash-enter:hover { border-color: var(--gold); background: var(--panel-3); transform: translateY(-2px) scale(1.03); box-shadow: var(--shadow-sm); }
.splash-enter svg { width: 13px; height: 13px; transition: transform 0.2s var(--ease-pop); }
.splash-enter:hover svg { transform: translateX(3px); }
.splash-hint { position: absolute; bottom: 26px; z-index: 2; font-family: var(--font-mono); font-size: 10px; color: var(--text-faint);
  letter-spacing: 0.5px; opacity: 0; animation: fadeUp 0.6s var(--ease) 2.4s forwards; }

@media (max-width: 860px) {
  #sidebar { position: fixed; left: 0; top: 57px; bottom: 0; z-index: 20; box-shadow: var(--shadow-lg); }
  .splash-title { font-size: 30px; }
  .splash-console { width: 240px; }
}
</style>
</head>
<body>
<div id="splash">
  <div class="scanline"></div>
  <div class="splash-mark">
    <svg viewBox="0 0 100 100">
      <circle class="ring" cx="50" cy="50" r="40"/>
      <path class="glass" d="M40 62a17 17 0 1 1 12-29 17 17 0 0 1-12 29Z M52 63l10 10"/>
      <path class="brackets" d="M33 38l-7 7 7 7 M67 38l7 7-7 7"/>
      <circle class="pulse-dot" cx="80" cy="24" r="3.2"/>
    </svg>
  </div>
  <div class="splash-title" id="splashTitle"></div>
  <div class="splash-tag">tracing every file, line by line</div>
  <div class="splash-console">
    <div class="splash-status" id="splashStatus">&nbsp;</div>
    <div class="splash-bar-track"><div class="splash-bar-fill" id="splashBarFill"></div></div>
    <div class="splash-pct" id="splashPct">0%</div>
  </div>
  <button class="splash-enter" id="splashEnter" type="button">
    <span>Enter the reading room</span>
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
  </button>
  <div class="splash-hint">click anywhere to skip</div>
</div>
<div id="ambient"></div>

<header>
  <div class="brand">
    <div class="seal">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5.2c-2.1-1.6-5.1-2.1-8.4-1.1v14.4c3.3-1 6.3-.5 8.4 1.1 2.1-1.6 5.1-2.1 8.4-1.1V4.1c-3.3-1-6.3-.5-8.4 1.1Z"/><path d="M12 5.2v14.4"/></svg>
    </div>
    <div class="brand-text">
      <h1>Context Engine</h1>
      <div class="tag">the reading room for your files</div>
    </div>
  </div>
  <div class="head-right">
    <span id="docCount" class="stamp"><span class="pulse"></span><span>loading&hellip;</span></span>
  </div>
</header>

<div id="layout">
  <div id="sidebar">
    <div class="sb-section">
      <div class="sb-title">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M5 21h14"/></svg>
        Add to the stacks
      </div>
      <div id="dropzone">
        <div class="dz-icon">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M5 21h14"/></svg>
        </div>
        <div class="dz-text">Drop files, a folder, or an archive</div>
        <div class="dz-sub">.pdf .docx .md .txt &mdash; or .zip .tar .rar .7z, unpacked automatically</div>
        <div class="dz-buttons">
          <button class="dz-btn c-teal" id="btnFiles" type="button">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z"/><path d="M14 3v5h5"/></svg>
            Files
          </button>
          <button class="dz-btn c-gold" id="btnFolder" type="button">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/></svg>
            Folder
          </button>
          <button class="dz-btn c-rose" id="btnArchive" type="button">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><path d="M9 4v16M9 8h3M9 13h3"/></svg>
            Archive
          </button>
        </div>
      </div>
      <input type="file" id="fileInput" multiple style="display:none">
      <input type="file" id="folderInput" webkitdirectory multiple style="display:none">
      <input type="file" id="archiveInput" accept=".zip,.tar,.gz,.tgz,.rar,.7z" multiple style="display:none">
    </div>

    <div id="progressWrap">
      <div id="progressCard">
        <div class="pg-head">
          <span class="lbl">Processing ticket</span>
          <button id="pgClose" title="Dismiss"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg></button>
        </div>
        <div id="progressSteps"></div>
      </div>
    </div>

    <div id="treeSection" class="sb-section">
      <div class="sb-title">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 6h16M4 12h16M4 18h10"/></svg>
        The stacks <span class="dim" id="treeCount"></span>
      </div>
      <div class="search-wrap">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>
        <input type="text" id="treeSearch" placeholder="Filter files&hellip;">
      </div>
      <div id="treeRoot"><div class="tree-empty">Loading index&hellip;</div></div>
      <div style="padding:14px 8px 4px 8px;">
        <button id="resetAllBtn" class="btn" style="width:100%;font-size:11px;" title="Delete everything and start fresh">Clear the whole workspace</button>
      </div>
    </div>
  </div>

  <div id="main">
    <div id="spotlight"></div>
    <div id="chat"></div>
    <div id="inputBar">
      <textarea id="textInput" rows="1" placeholder="Ask about your documents&hellip;"></textarea>
      <button id="sendBtn" title="Send">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
      </button>
    </div>
  </div>
</div>

<div id="modalOverlay">
  <div class="modal-card">
    <div class="modal-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M9 7V4h6v3M6 7l1 13a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-13"/></svg></div>
    <h3 id="modalTitle">Delete this?</h3>
    <p id="modalBody">This can't be undone.</p>
    <div class="modal-actions">
      <button class="btn" id="modalCancel">Keep it</button>
      <button class="btn danger" id="modalConfirm">Delete</button>
    </div>
  </div>
</div>

<div id="toastWrap"></div>

<script>
const ICON_OK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 13l4 4L19 7"/></svg>';
const ICON_ERR = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>';
const ICON_WARN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 9v4M12 17h.01M10.3 3.9L2.7 18a1.5 1.5 0 0 0 1.3 2.2h16a1.5 1.5 0 0 0 1.3-2.2L13.7 3.9a1.5 1.5 0 0 0-2.6 0Z"/></svg>';
const ICON_BOX = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M3 8l9-5 9 5-9 5-9-5Z"/><path d="M3 8v8l9 5 9-5V8"/><path d="M12 13v8"/></svg>';
const ICON_STACK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19h16M4 5h16M4 12h16"/></svg>';
const ICON_TRASH = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M9 7V4h6v3M6 7l1 13a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-13"/></svg>';
const ICON_FOLDER = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/></svg>';
const ICON_CHEV = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>';
const ICON_BOT = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5.2c-2.1-1.6-5.1-2.1-8.4-1.1v14.4c3.3-1 6.3-.5 8.4 1.1 2.1-1.6 5.1-2.1 8.4-1.1V4.1c-3.3-1-6.3-.5-8.4 1.1Z"/><path d="M12 5.2v14.4"/></svg>';
const ICON_USER = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="3.5"/><path d="M4.5 20c1.4-3.6 4.4-5.5 7.5-5.5s6.1 1.9 7.5 5.5"/></svg>';

const chat = document.getElementById('chat');
const textInput = document.getElementById('textInput');
const sendBtn = document.getElementById('sendBtn');
const docCount = document.getElementById('docCount');
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const folderInput = document.getElementById('folderInput');
const archiveInput = document.getElementById('archiveInput');
const progressWrap = document.getElementById('progressWrap');
const progressSteps = document.getElementById('progressSteps');
const treeRoot = document.getElementById('treeRoot');
const treeSearch = document.getElementById('treeSearch');
const treeCount = document.getElementById('treeCount');
const resetAllBtn = document.getElementById('resetAllBtn');
const sidebar = document.getElementById('sidebar');
const main = document.getElementById('main');
const spotlight = document.getElementById('spotlight');
const modalOverlay = document.getElementById('modalOverlay');
const modalTitle = document.getElementById('modalTitle');
const modalBody = document.getElementById('modalBody');
const modalCancel = document.getElementById('modalCancel');
const modalConfirm = document.getElementById('modalConfirm');
const toastWrap = document.getElementById('toastWrap');

let firstMessage = true;

/* ---------------- ambient cursor spotlight ---------------- */
main.addEventListener('pointermove', (e) => {
  const r = main.getBoundingClientRect();
  spotlight.style.setProperty('--mx', (e.clientX - r.left) + 'px');
  spotlight.style.setProperty('--my', (e.clientY - r.top) + 'px');
});

/* ---------------- toasts ---------------- */
function toast(msg, kind) {
  const el = document.createElement('div');
  el.className = 'toast ' + (kind || '');
  const icon = kind === 'err' ? ICON_ERR : kind === 'ok' ? ICON_OK : ICON_WARN;
  el.innerHTML = '<span>' + icon + '</span><span>' + msg + '</span>';
  toastWrap.appendChild(el);
  setTimeout(() => {
    el.classList.add('leaving');
    setTimeout(() => el.remove(), 280);
  }, 3200);
}

/* ---------------- delete confirmation modal ---------------- */
let pendingDelete = null;

function askDelete(kind, path, name) {
  pendingDelete = { kind, path };
  modalTitle.textContent = kind === 'folder' ? 'Remove this folder?' : 'Remove this file?';
  modalBody.innerHTML = "This will remove <b>" + escapeHtml(name) + "</b>" +
    (kind === 'folder' ? " and everything inside it" : "") +
    " from disk and from the index. This can't be undone.";
  modalOverlay.classList.add('show');
}

function askResetAll() {
  pendingDelete = { kind: 'reset', path: null };
  modalTitle.textContent = 'Clear the entire workspace?';
  modalBody.innerHTML = "This deletes <b>everything</b> ever uploaded &mdash; every file, " +
    "folder, and archive &mdash; from disk and from both indexes, so old or stale " +
    "uploads (say, leftovers from a previous session or another machine) " +
    "can't keep affecting answers. This can't be undone.";
  modalOverlay.classList.add('show');
}

resetAllBtn.addEventListener('click', askResetAll);

function closeModal() {
  modalOverlay.classList.remove('show');
  pendingDelete = null;
}

modalCancel.addEventListener('click', closeModal);
modalOverlay.addEventListener('click', (e) => { if (e.target === modalOverlay) closeModal(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && modalOverlay.classList.contains('show')) closeModal(); });

modalConfirm.addEventListener('click', async () => {
  if (!pendingDelete) return;
  const { kind, path } = pendingDelete;
  modalConfirm.disabled = true;

  if (kind === 'reset') {
    modalConfirm.textContent = 'Clearing\\u2026';
    try {
      const r = await fetch('/api/reset', { method: 'POST' });
      const d = await r.json();
      if (!r.ok) {
        toast(d.error || 'Reset failed.', 'err');
      } else {
        toast('Workspace cleared.', 'ok');
        refreshDocCount();
        refreshTree();
      }
    } catch (e) {
      toast('Network error while resetting.', 'err');
    }
    modalConfirm.disabled = false;
    modalConfirm.textContent = 'Delete';
    closeModal();
    return;
  }

  modalConfirm.textContent = 'Deleting\\u2026';
  try {
    const r = await fetch('/api/entry', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ type: kind, path: path }),
    });
    const d = await r.json();
    if (!r.ok) {
      toast(d.error || 'Delete failed.', 'err');
    } else {
      toast((kind === 'folder' ? 'Folder' : 'File') + ' removed.', 'ok');
      refreshDocCount();
      refreshTree();
    }
  } catch (e) {
    toast('Network error while deleting.', 'err');
  }
  modalConfirm.disabled = false;
  modalConfirm.textContent = 'Delete';
  closeModal();
});

/* ---------------- typewriter reveal for replies ---------------- */
function typewriterInto(el, text) {
  el.classList.add('writing');
  const total = text.length;
  const duration = Math.min(2200, 300 + total * 4);
  const start = performance.now();
  let skipped = false;
  function finish() { el.textContent = text; el.classList.remove('writing'); }
  function frame(now) {
    if (skipped) { finish(); return; }
    const elapsed = now - start;
    const count = Math.min(total, Math.floor((elapsed / duration) * total));
    el.textContent = text.slice(0, count);
    chat.scrollTop = chat.scrollHeight;
    if (count < total) requestAnimationFrame(frame);
    else finish();
  }
  el.addEventListener('click', () => { skipped = true; }, { once: true });
  requestAnimationFrame(frame);
}

const SUGGESTIONS = [
  "What's in my repository?",
  'Summarize the longest document',
  'Find mentions of "architecture"',
];

function showWelcome() {
  chat.innerHTML = '';
  const w = document.createElement('div');
  w.id = 'welcome';
  w.innerHTML = '<div class="w-mark">' + ICON_BOX + '</div><h2>Ask about your documents</h2>' +
    "<p>Pin a PDF, a folder of notes, or a whole zipped archive to the stacks on the left, then ask anything " +
    "about what's inside &mdash; the agent only pulls in the exact slices it needs.</p>" +
    '<div class="chips">' + SUGGESTIONS.map(s => '<div class="chip">' + escapeHtml(s) + '</div>').join('') + '</div>';
  chat.appendChild(w);
  w.querySelectorAll('.chip').forEach(chip => {
    chip.addEventListener('click', () => {
      textInput.value = chip.textContent;
      sendMessage();
    });
  });
}

function addMsg(text, cls) {
  if (firstMessage) { chat.innerHTML = ''; firstMessage = false; }
  const row = document.createElement('div');
  row.className = 'msg-row ' + cls;
  if (cls !== 'sys') {
    const av = document.createElement('div');
    av.className = 'avatar ' + (cls === 'user' ? 'user-av' : 'bot-av');
    av.innerHTML = cls === 'user' ? ICON_USER : ICON_BOT;
    row.appendChild(av);
  }
  const div = document.createElement('div');
  div.className = 'msg';
  const textSpan = document.createElement('span');
  textSpan.className = 'msg-text';
  div.appendChild(textSpan);
  row.appendChild(div);
  chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
  if (cls === 'bot') {
    typewriterInto(textSpan, text);
  } else {
    textSpan.textContent = text;
  }
  return row;
}

function addTyping() {
  const row = document.createElement('div');
  row.className = 'msg-row bot';
  const av = document.createElement('div');
  av.className = 'avatar bot-av';
  av.innerHTML = ICON_BOT;
  row.appendChild(av);
  const div = document.createElement('div');
  div.className = 'msg typing-msg';
  div.innerHTML = '<span></span><span></span><span></span>';
  row.appendChild(div);
  chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
  return row;
}

async function refreshDocCount() {
  try {
    const r = await fetch('/api/docs');
    const d = await r.json();
    docCount.innerHTML = '<span class="pulse"></span><span><b>' + d.total + '</b> doc' + (d.total === 1 ? '' : 's') + ' shelved</span>';
  } catch (e) {
    docCount.textContent = '';
  }
}

const chatHistory = [];  // {role: 'user'|'assistant', content: string}[] -- this
                          // conversation only (cleared on page reload). Sent with
                          // every /api/chat call so follow-up questions ("explain
                          // the whole summary on what this does") still have
                          // something to refer back to.

async function sendMessage() {
  const text = textInput.value.trim();
  if (!text) return;
  addMsg(text, 'user');
  textInput.value = '';
  textInput.style.height = 'auto';
  sendBtn.disabled = true;
  sendBtn.classList.add('stamped');
  setTimeout(() => sendBtn.classList.remove('stamped'), 220);
  const typing = addTyping();
  // Without an abort timeout here, a stuck/slow backend call left the send
  // button disabled forever with zero feedback -- indistinguishable from
  // the whole app being dead. This gives it a hard ceiling and always
  // re-enables input afterward, success or not. 180s matches the backend
  // OpenAI client's own timeout (bumped from 90s now that 70b -- slower
  // than 8b, especially on a cold first call -- is the recommended model).
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 360000);
  try {
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text, history: chatHistory}),
      signal: controller.signal
    });
    const d = await r.json();
    typing.remove();
    if (!r.ok) {
      addMsg(d.error || 'Something went wrong.', 'err');
    } else {
      addMsg(d.reply, 'bot');
      chatHistory.push({role: 'user', content: text});
      chatHistory.push({role: 'assistant', content: d.reply});
    }
  } catch (e) {
    typing.remove();
    if (e.name === 'AbortError') {
      addMsg('That took too long and was cancelled (360s). The server may still finish it in the background -- try asking again, or a narrower question.', 'err');
    } else {
      addMsg('Network error talking to the server.', 'err');
    }
  } finally {
    clearTimeout(timeoutId);
  }
  sendBtn.disabled = false;
}

sendBtn.addEventListener('click', sendMessage);
textInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
textInput.addEventListener('input', () => {
  textInput.style.height = 'auto';
  textInput.style.height = textInput.scrollHeight + 'px';
});

/* ---------------- upload + live progress ---------------- */

document.getElementById('btnFiles').addEventListener('click', () => fileInput.click());
document.getElementById('btnFolder').addEventListener('click', () => folderInput.click());
document.getElementById('btnArchive').addEventListener('click', () => archiveInput.click());
dropzone.addEventListener('click', () => fileInput.click());

['dragenter', 'dragover'].forEach(evt =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); e.stopPropagation(); dropzone.classList.add('drag'); }));
['dragleave', 'drop'].forEach(evt =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); e.stopPropagation(); dropzone.classList.remove('drag'); }));

dropzone.addEventListener('drop', async (e) => {
  const items = e.dataTransfer.items;
  if (items && items.length && items[0].webkitGetAsEntry) {
    const files = await collectDroppedFiles(items);
    if (files.length) uploadFiles(files);
  } else if (e.dataTransfer.files.length) {
    uploadFiles(Array.from(e.dataTransfer.files));
  }
});

function collectDroppedFiles(items) {
  const out = [];
  const walkEntry = (entry, path) => new Promise((resolve) => {
    if (entry.isFile) {
      entry.file((file) => {
        file.__relpath = path + file.name;
        out.push(file);
        resolve();
      });
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      reader.readEntries(async (entries) => {
        await Promise.all(entries.map(en => walkEntry(en, path + entry.name + '/')));
        resolve();
      });
    } else { resolve(); }
  });
  const tasks = [];
  for (let i = 0; i < items.length; i++) {
    const entry = items[i].webkitGetAsEntry && items[i].webkitGetAsEntry();
    if (entry) tasks.push(walkEntry(entry, ''));
  }
  return Promise.all(tasks).then(() => out);
}

[[fileInput, false], [folderInput, true], [archiveInput, false]].forEach(([input]) => {
  input.addEventListener('change', () => { uploadFiles(Array.from(input.files)); input.value = ''; });
});

const ARCHIVE_RE = /\\.(zip|tar|gz|tgz|rar|7z)$/i;

function stepIcon(kind) {
  if (kind === 'spin') return '<span class="spin"></span>';
  if (kind === 'ok') return ICON_OK;
  if (kind === 'err') return ICON_ERR;
  if (kind === 'warn') return ICON_WARN;
  return '&#8226;';
}

function addStep(html, cls) {
  const row = document.createElement('div');
  row.className = 'pg-step ' + (cls || '');
  row.innerHTML = html;
  progressSteps.appendChild(row);
  // The progress card no longer scrolls internally (the whole sidebar
  // does), so just make sure the sidebar itself follows new lines down.
  sidebar.scrollTop = sidebar.scrollHeight;
  return row;
}

function addGroup(label) {
  const el = document.createElement('div');
  el.className = 'pg-group';
  el.textContent = label;
  progressSteps.appendChild(el);
}

function markLastSpinnerDone(cls) {
  const spinners = progressSteps.querySelectorAll('.pg-step .spin');
  if (spinners.length) {
    const row = spinners[spinners.length - 1].closest('.pg-step');
    row.className = 'pg-step ' + cls;
    row.querySelector('.icon').innerHTML = stepIcon(cls === 'err' ? 'err' : 'ok');
  }
}

async function uploadFiles(fileList) {
  if (!fileList.length) return;
  const formData = new FormData();
  for (const f of fileList) {
    formData.append('files', f);
    formData.append('relpaths', f.__relpath || f.webkitRelativePath || f.name);
  }

  progressSteps.innerHTML = '';
  progressWrap.classList.add('show');
  const hasArchive = fileList.some(f => ARCHIVE_RE.test(f.__relpath || f.webkitRelativePath || f.name));
  addStep('<span class="icon"><span class="spin"></span></span><span class="txt">Uploading ' +
    fileList.length + ' file(s)' + (hasArchive ? ' <b>(archive detected)</b>' : '') + '&hellip;</span>');

  let resp;
  try {
    resp = await fetch('/api/upload', { method: 'POST', body: formData });
  } catch (e) {
    markLastSpinnerDone('err');
    addStep('<span class="icon">' + ICON_ERR + '</span><span class="txt">Network error reaching the server.</span>', 'err');
    toast('Upload failed: network error.', 'err');
    return;
  }

  let data;
  try {
    data = await resp.json();
  } catch (e) {
    markLastSpinnerDone('err');
    addStep('<span class="icon">' + ICON_ERR + '</span><span class="txt">Server error (' + resp.status + ') &mdash; not a valid response.</span>', 'err');
    toast('Upload failed: server error.', 'err');
    return;
  }

  if (!resp.ok) {
    markLastSpinnerDone('err');
    addStep('<span class="icon">' + ICON_ERR + '</span><span class="txt">' + (data.error || 'Upload failed.') + '</span>', 'err');
    toast(data.error || 'Upload failed.', 'err');
    return;
  }

  markLastSpinnerDone('ok');
  watchJob(data.job_id);
}

function watchJob(jobId) {
  const es = new EventSource('/api/upload/events/' + jobId);
  let extractGroupShown = false, indexGroupShown = false;

  es.onmessage = (e) => {
    let evt;
    try { evt = JSON.parse(e.data); } catch (err) { return; }
    if (!evt.stage) return;

    if (evt.stage === 'upload' && evt.phase === 'saved') {
      return;
    }

    if (evt.stage === 'extract') {
      if (!extractGroupShown) { addGroup('Sandbox + extraction'); extractGroupShown = true; }
      if (evt.phase === 'start') {
        addStep('<span class="icon">' + ICON_BOX + '</span><span class="txt">Found <b>' + evt.count +
          '</b> archive(s) to extract</span>');
      } else if (evt.phase === 'sandbox') {
        addStep('<span class="icon"><span class="spin"></span></span><span class="txt">Sandbox-checking <b>' +
          evt.archive + '</b> (zip-bomb ratio, size caps, path traversal)&hellip;</span>');
      } else if (evt.phase === 'done') {
        markLastSpinnerDone('ok');
        addStep('<span class="icon">' + ICON_OK + '</span><span class="txt"><b>' + evt.archive + '</b> (' +
          (evt.format || '').toUpperCase() + ') &mdash; kept ' + evt.kept + ', dropped ' + evt.dropped + '</span>', 'ok');
      } else if (evt.phase === 'rejected') {
        markLastSpinnerDone('err');
        addStep('<span class="icon">' + ICON_ERR + '</span><span class="txt"><b>' + evt.archive +
          '</b> rejected by sandbox: ' + (evt.checks || []).join(', ') + '</span>', 'err');
      }
    }

    if (evt.stage === 'index') {
      if (!indexGroupShown) { addGroup('Indexing'); indexGroupShown = true; }
      if (evt.phase === 'scanned') {
        addStep('<span class="icon">' + ICON_STACK + '</span><span class="txt">Scanned <b>' + evt.seen +
          '</b> file(s) &mdash; ' + evt.to_process + ' to process, ' + evt.skipped_unchanged + ' unchanged</span>');
      } else if (evt.phase === 'file_done') {
        const cached = evt.from_cache ? ' <span style="opacity:.7">(cache)</span>' : '';
        addStep('<span class="icon">' + ICON_OK + '</span><span class="txt"><b>' + evt.file + '</b> &mdash; ' +
          evt.sections + ' section(s)' + cached + '</span>', 'ok');
      } else if (evt.phase === 'error') {
        addStep('<span class="icon">' + ICON_ERR + '</span><span class="txt"><b>' + evt.file + '</b>: ' + evt.error + '</span>', 'err');
      }
    }

    if (evt.stage === 'complete') {
      addGroup('Done');
      addStep('<span class="icon">' + ICON_OK + '</span><span class="txt">Indexed &mdash; ' + evt.newly_extracted +
        ' new, ' + evt.from_cache + ' from cache, ' + evt.skipped_unchanged + ' unchanged' +
        (evt.unreadable ? ', ' + evt.unreadable + ' unreadable' : '') + '</span>', 'ok');
      toast('Upload indexed successfully.', 'ok');
      refreshDocCount();
      refreshTree();
      es.close();
    }
    if (evt.stage === 'failed') {
      addStep('<span class="icon">' + ICON_ERR + '</span><span class="txt">' + evt.error + '</span>', 'err');
      toast('Upload processing failed.', 'err');
      es.close();
    }
  };
  es.onerror = () => { es.close(); };
}

document.getElementById('pgClose').addEventListener('click', () => progressWrap.classList.remove('show'));

/* ---------------- the stacks (file tree) ---------------- */

const CALLNO = { pdf: 'PDF', docx: 'DOCX', md: 'MD', markdown: 'MD', txt: 'TXT', text: 'TXT' };
let treeData = [];
const sectionCache = new Map();

function countAll(nodes) {
  let n = 0;
  for (const node of nodes) {
    if (node.type === 'file') n++;
    else n += countAll(node.children);
  }
  return n;
}

async function refreshTree() {
  try {
    const r = await fetch('/api/tree');
    const d = await r.json();
    treeData = d.tree || [];
    treeCount.textContent = treeData.length ? ('(' + countAll(treeData) + ')') : '';
    renderTree(treeData);
  } catch (e) {
    treeRoot.innerHTML = '<div class="tree-empty">Couldn\\'t load the index.</div>';
  }
}

function renderTree(nodes) {
  treeRoot.innerHTML = '';
  if (!nodes.length) {
    treeRoot.innerHTML = '<div class="tree-empty">' + ICON_BOX + 'Nothing pinned yet.<br>Drop a file, folder, or archive above to get started.</div>';
    return;
  }
  treeRoot.appendChild(buildLevel(nodes, true, ''));
}

function buildLevel(nodes, isRoot, parentPath) {
  const wrap = document.createElement('div');
  for (const node of nodes) {
    wrap.appendChild(buildNode(node, isRoot, parentPath));
  }
  return wrap;
}

function buildNode(node, openByDefault, parentPath) {
  const container = document.createElement('div');
  container.className = 'tnode';

  const row = document.createElement('div');
  row.className = 'trow';

  if (node.type === 'folder') {
    const folderPath = parentPath ? (parentPath + '/' + node.name) : node.name;
    row.classList.add('is-folder');
    row.innerHTML = '<span class="chev' + (openByDefault ? ' open' : '') + '">' + ICON_CHEV + '</span>' +
      '<span class="name">' + escapeHtml(node.name) + '</span>' +
      '<span class="count-badge">' + node.children.length + '</span>' +
      '<span class="row-actions"><button class="row-del" title="Delete folder" data-del-kind="folder" data-del-path="' +
      escapeHtml(folderPath) + '" data-del-name="' + escapeHtml(node.name) + '">' + ICON_TRASH + '</button></span>';
    const childrenWrap = buildLevel(node.children, false, folderPath);
    childrenWrap.className = 'children' + (openByDefault ? '' : ' collapsed');
    row.addEventListener('click', (e) => {
      if (e.target.closest('.row-del')) return;
      const chev = row.querySelector('.chev');
      chev.classList.toggle('open');
      childrenWrap.classList.toggle('collapsed');
    });
    container.appendChild(row);
    container.appendChild(childrenWrap);
  } else {
    const isCodeOnly = node.sections === null || node.sections === undefined;
    const badge = isCodeOnly ? (CALLNO[node.doc_type] || (node.doc_type || 'CODE').toUpperCase())
                              : (CALLNO[node.doc_type] || 'DOC') + ' &middot;' + node.sections;
    row.classList.add('is-file');
    row.innerHTML = '<span class="hole"></span>' +
      '<span class="name" title="' + escapeHtml(node.path) + '">' + escapeHtml(node.name) + '</span>' +
      '<span class="callno">' + badge + '</span>' +
      '<span class="row-actions"><button class="row-del" title="Delete file" data-del-kind="file" data-del-path="' +
      escapeHtml(node.path) + '" data-del-name="' + escapeHtml(node.name) + '">' + ICON_TRASH + '</button></span>';
    const secWrap = document.createElement('div');
    secWrap.className = 'sections collapsed';
    if (isCodeOnly) {
      // Code-only files (indexed via the code pipeline, not the document
      // pipeline) have no document sections to expand here -- ask the
      // agent directly instead (e.g. "what does this file do").
      secWrap.innerHTML = '<div class="sec-row" style="opacity:.6">code file &mdash; ask the assistant about it directly</div>';
    }
    row.addEventListener('click', async (e) => {
      if (e.target.closest('.row-del')) return;
      if (isCodeOnly) {
        const opening = secWrap.classList.contains('collapsed');
        secWrap.classList.toggle('collapsed', !opening);
        return;
      }
      const opening = secWrap.classList.contains('collapsed');
      secWrap.classList.toggle('collapsed', !opening);
      if (opening && !sectionCache.has(node.path)) {
        secWrap.innerHTML = '<div class="sec-row"><span class="spin"></span>&nbsp;loading&hellip;</div>';
        try {
          const r = await fetch('/api/doc_sections?doc=' + encodeURIComponent(node.path));
          const d = await r.json();
          sectionCache.set(node.path, d.sections || []);
        } catch (e) { sectionCache.set(node.path, []); }
        renderSections(secWrap, sectionCache.get(node.path));
      } else if (opening) {
        renderSections(secWrap, sectionCache.get(node.path));
      }
    });
    container.appendChild(row);
    container.appendChild(secWrap);
  }

  const delBtn = row.querySelector('.row-del');
  if (delBtn) {
    delBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      askDelete(delBtn.dataset.delKind, delBtn.dataset.delPath, delBtn.dataset.delName);
    });
  }

  return container;
}

function renderSections(wrap, sections) {
  if (!sections.length) {
    wrap.innerHTML = '<div class="sec-row" style="opacity:.6">no sections</div>';
    return;
  }
  wrap.innerHTML = sections.map(s =>
    '<div class="sec-row" style="padding-left:' + (Math.max(0, s.level - 1) * 10) + 'px">' +
    '<span class="dot">&#8226;</span><span>' + escapeHtml(s.title) + '</span></div>'
  ).join('');
}

function escapeHtml(s) {
  return (s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

treeSearch.addEventListener('input', () => {
  const q = treeSearch.value.trim().toLowerCase();
  if (!q) { renderTree(treeData); return; }
  const filterNodes = (nodes) => nodes
    .map(n => {
      if (n.type === 'file') return n.name.toLowerCase().includes(q) ? n : null;
      const kept = filterNodes(n.children);
      return kept.length ? { ...n, children: kept } : null;
    })
    .filter(Boolean);
  renderTree(filterNodes(treeData));
});

refreshDocCount();
refreshTree();
showWelcome();

/* ================= splash boot sequence ================= */
(function () {
  const splash = document.getElementById('splash');
  const titleEl = document.getElementById('splashTitle');
  const statusEl = document.getElementById('splashStatus');
  const barFill = document.getElementById('splashBarFill');
  const pctEl = document.getElementById('splashPct');
  const enterBtn = document.getElementById('splashEnter');

  // Stagger "Code-Auditor" in letter by letter, each with its own delay,
  // keeping the hyphen as its own accented glyph rather than just text.
  const WORD = 'Code-Auditor';
  let delay = 0;
  [...WORD].forEach((ch) => {
    const span = document.createElement('span');
    span.className = 'letter' + (ch === '-' ? ' dash' : '');
    span.textContent = ch === '-' ? '\\u2014' : ch;
    span.style.animationDelay = delay + 's';
    titleEl.appendChild(span);
    delay += ch === '-' ? 0.02 : 0.045;
  });

  const STATUS_LINES = [
    'Waking up the archive\\u2026',
    'Sweeping the stacks for new files\\u2026',
    'Cross-checking documents and code\\u2026',
    'Warming up the reasoning engine\\u2026',
    'Squaring away the shelves\\u2026',
    'Ready.',
  ];

  let pct = 0;
  let statusIdx = 0;
  let finished = false;
  let timers = [];

  function setStatus(i) {
    statusEl.style.opacity = 0;
    setTimeout(() => {
      statusEl.textContent = STATUS_LINES[i];
      statusEl.style.transition = 'opacity 0.25s ease';
      statusEl.style.opacity = 1;
    }, 120);
  }

  function tick() {
    if (finished) return;
    // Uneven, slightly randomized steps read as more "alive" than a
    // perfectly linear bar -- it occasionally pauses like real work.
    pct = Math.min(100, pct + (6 + Math.random() * 14));
    barFill.style.width = pct + '%';
    pctEl.textContent = Math.floor(pct) + '%';
    const targetStatus = Math.min(STATUS_LINES.length - 1, Math.floor((pct / 100) * (STATUS_LINES.length - 1)));
    if (targetStatus !== statusIdx) { statusIdx = targetStatus; setStatus(statusIdx); }
    if (pct >= 100) {
      finished = true;
      enterBtn.classList.add('ready');
      timers.push(setTimeout(() => { if (splash && !splash.classList.contains('exiting')) exitSplash(); }, 1400));
      return;
    }
    timers.push(setTimeout(tick, 220 + Math.random() * 260));
  }
  setStatus(0);
  timers.push(setTimeout(tick, 350));

  function skipToReady() {
    if (finished) return;
    finished = true;
    timers.forEach(clearTimeout);
    pct = 100;
    barFill.style.width = '100%';
    pctEl.textContent = '100%';
    setStatus(STATUS_LINES.length - 1);
    enterBtn.classList.add('ready');
  }

  function exitSplash(evt) {
    if (splash.classList.contains('exiting') || splash.classList.contains('hidden')) return;
    const x = evt ? evt.clientX : window.innerWidth / 2;
    const y = evt ? evt.clientY : window.innerHeight / 2;
    splash.style.setProperty('--cx', x + 'px');
    splash.style.setProperty('--cy', y + 'px');
    splash.classList.add('exiting');
    setTimeout(() => splash.classList.add('hidden'), 950);
  }

  splash.addEventListener('click', (e) => {
    if (e.target.closest('#splashEnter')) return;
    if (!finished) { skipToReady(); return; }
    exitSplash(e);
  });
  enterBtn.addEventListener('click', (e) => { e.stopPropagation(); exitSplash(e); });
  document.addEventListener('keydown', (e) => {
    if (splash.classList.contains('hidden')) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      if (!finished) skipToReady(); else exitSplash();
    }
  });
})();
</script>
</body>
</html>
"""
