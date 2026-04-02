"""Hybrid retrieval: Postgres (structured) + FAISS (semantic), then dedupe by clip identity."""
from __future__ import annotations

from typing import Any

from app.db.postgres import fetch_metadata
from app.db.vector_store import search_vectors


def _dedupe_key(item: dict[str, Any]) -> str:
    """Stable key so the same clip from SQL and vector paths appears once."""
    if item.get("id"):
        return str(item["id"])
    return f"{item.get('title','')}|{item.get('source_uri','')}"


def retrieve_candidates(parsed_query: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge structured and semantic hits; ``parsed_query['raw']`` drives the embedding query text."""
    structured = fetch_metadata(parsed_query)
    raw = parsed_query.get("raw") or ""
    semantic = search_vectors(raw) if raw.strip() else []

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in structured + semantic:
        key = _dedupe_key(item)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out
