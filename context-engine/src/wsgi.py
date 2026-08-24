import os
import sys

import agent
import index_my_docs
import web_app
from cache import SymbolCache
from doc_storage import DocStore
from storage import IndexStore

os.makedirs(web_app.UPLOAD_ROOT, exist_ok=True)
web_app._verbose = os.environ.get("CE_VERBOSE", "1") == "1"
web_app._store = DocStore(agent.DB_PATH)
web_app._code_store = IndexStore(agent.CODE_DB_PATH)
web_app._cache = SymbolCache(index_my_docs.CACHE_PATH)

print(f"[wsgi] docs index: {agent.DB_PATH}", file=sys.stderr)
print(f"[wsgi] code index: {agent.CODE_DB_PATH}", file=sys.stderr)

app = web_app.app
