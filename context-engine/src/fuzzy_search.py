"""
fuzzy_search.py

Tier 4 of the indexing chain: cached vector embeddings, opt-in, last
resort only — the tier used when grep (Tier 3) and find_definition
(exact symbol lookup) have both already come back empty, e.g. the user
described something conceptually ("the function that validates login
tokens") rather than naming it or giving a literal string to match.

Design choices, all deliberate:

  - Reuses the existing NIM/OpenAI-compatible `client` agent.py already
    holds. No new heavy local-embedding dependency (no sentence-
    transformers, no local model download) — one extra HTTP call to the
    same endpoint everything else already talks to.

  - Lazy: embeddings are only generated the first time fuzzy_search()
    actually runs against a given repo. index_repo() never calls this —
    indexing stays fast and free of any network dependency.

  - Cached: a small DuckDB table `symbol_embeddings`, created on first
    use, keyed by content_hash:name:line so a symbol's embedding is
    computed once and reused across repeat questions against an
    unchanged repo. A repeat fuzzy question costs exactly one
    query-embedding call, not a re-embed of every symbol.

  - Fails soft: if the embeddings endpoint isn't reachable (model
    unavailable, no network, bad/missing key), this returns a plain-text
    explanatory string instead of raising — so an embeddings-specific
    outage doesn't look like the whole agent crashing, and the model can
    reason about the failure ("try grep instead") rather than just
    seeing an unhandled tool error.
"""

from __future__ import annotations
import math
import os

from openai import OpenAI

from storage import IndexStore
from toon import toon_table

EMBED_MODEL = os.environ.get("NIM_EMBED_MODEL", "nvidia/nv-embedqa-e5-v5")

FUZZY_MAX_RESULTS = 10
FUZZY_CANDIDATE_CAP = 500  # don't embed/compare against an unbounded symbol set


def _ensure_embedding_table(store: IndexStore):
    with store._lock:
        store.conn.execute(
            "CREATE TABLE IF NOT EXISTS symbol_embeddings ("
            "cache_key VARCHAR PRIMARY KEY, "
            "name VARCHAR NOT NULL, file VARCHAR NOT NULL, line INTEGER NOT NULL, "
            "type VARCHAR NOT NULL, embedding DOUBLE[] NOT NULL)"
        )


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _embed(client: OpenAI, texts: list[str], input_type: str) -> list[list[float]]:
    """input_type is "passage" for indexed symbols, "query" for the
    user's question — nv-embedqa models use asymmetric embeddings, and
    NIM's API accepts an `extra_body` for the input_type field."""
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
        extra_body={"input_type": input_type, "truncate": "END"},
    )
    return [item.embedding for item in response.data]


def fuzzy_search(client: OpenAI, store: IndexStore, query: str, limit: int = FUZZY_MAX_RESULTS) -> str:
    """LAST RESORT retrieval tier. Embeds `query` and every indexed
    symbol (using the cache so repeat calls are cheap), returns the
    `limit` closest by cosine similarity. Never raises — any failure
    (network, auth, model not found) is returned as a plain-text
    explanation so the calling agent can fall back to grep/find_definition
    instead of the whole tool call erroring out."""
    try:
        _ensure_embedding_table(store)

        with store._lock:
            rows = store.conn.execute(
                "SELECT name, file, folder, line, type FROM symbols LIMIT ?",
                (FUZZY_CANDIDATE_CAP,),
            ).fetchall()
        if not rows:
            return (
                "No indexed symbols to search. fuzzy_search only covers "
                "code symbols (Tier 1/2) — if this repo is mostly raw-text "
                "(Tier 3) files, use grep instead."
            )

        file_hash_cache: dict[str, str] = {}
        candidates = []  # (cache_key, name, file, line, type, text_for_embedding)
        for name, file, folder, line, type_ in rows:
            if file not in file_hash_cache:
                frow = store.get_file_row(file)
                file_hash_cache[file] = frow.content_hash if frow else file
            cache_key = f"{file_hash_cache[file]}:{name}:{line}"
            candidates.append((cache_key, name, file, line, type_))

        cached_embeddings: dict[str, list[float]] = {}
        keys = [c[0] for c in candidates]
        if keys:
            placeholders = ",".join("?" for _ in keys)
            with store._lock:
                cached_rows = store.conn.execute(
                    f"SELECT cache_key, embedding FROM symbol_embeddings "
                    f"WHERE cache_key IN ({placeholders})",
                    keys,
                ).fetchall()
            cached_embeddings = {k: list(v) for k, v in cached_rows}

        to_embed = [c for c in candidates if c[0] not in cached_embeddings]
        if to_embed:
            texts = [f"{type_} {name} in {file}" for _, name, file, _line, type_ in to_embed]
            new_vecs = _embed(client, texts, input_type="passage")
            with store._lock:
                for (cache_key, name, file, line, type_), vec in zip(to_embed, new_vecs):
                    cached_embeddings[cache_key] = vec
                    store.conn.execute(
                        "INSERT INTO symbol_embeddings (cache_key, name, file, line, type, embedding) "
                        "VALUES (?,?,?,?,?,?) ON CONFLICT (cache_key) DO NOTHING",
                        (cache_key, name, file, line, type_, vec),
                    )
                store.conn.commit()

        query_vec = _embed(client, [query], input_type="query")[0]

        scored = []
        for cache_key, name, file, line, type_ in candidates:
            vec = cached_embeddings.get(cache_key)
            if vec is None:
                continue
            scored.append((_cosine(query_vec, vec), name, file, line, type_))
        scored.sort(key=lambda t: t[0], reverse=True)

        top = scored[:limit]
        result_rows = [
            {"name": name, "file": file, "line": line, "type": type_, "score": round(score, 3)}
            for score, name, file, line, type_ in top
        ]
        return toon_table("matches", result_rows, ["name", "file", "line", "type", "score"])

    except Exception as e:
        return (
            f"fuzzy_search unavailable ({e}). This is an embeddings-endpoint "
            "issue, not a problem with the index itself — try grep or "
            "find_definition instead."
        )
