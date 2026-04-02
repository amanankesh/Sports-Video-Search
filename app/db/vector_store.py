"""FAISS index + JSON sidecar for semantic clip search (inner product on L2-normalized embeddings).

Loaded once at app startup; rebuilt offline via ``scripts/ingest`` / ``rebuild_index``.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.config import get_settings
from app.utils.embeddings import embed_text, l2_normalize

_log = logging.getLogger(__name__)

# Serialize load/search vs ingest rebuild (index is read-mostly after startup).
_lock = threading.RLock()
_index: faiss.Index | None = None
# Parallel list to FAISS row order: metadata[i] matches vector i.
_metadata: list[dict[str, Any]] = []


def _paths() -> tuple[Path, Path]:
    s = get_settings()
    return Path(s.faiss_index_path), Path(s.faiss_metadata_path)


def load_vector_index() -> None:
    """Load FAISS index + metadata from disk (call at process startup)."""
    global _index, _metadata
    idx_path, meta_path = _paths()
    with _lock:
        if not idx_path.is_file() or not meta_path.is_file():
            _index = None
            _metadata = []
            _log.info("No FAISS index at %s — vector search returns empty until ingest.", idx_path)
            return
        try:
            index = faiss.read_index(str(idx_path))
            with open(meta_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            items = payload.get("items", [])
            if index.ntotal != len(items):
                _log.error(
                    "FAISS ntotal (%s) != metadata count (%s); skipping load.",
                    index.ntotal,
                    len(items),
                )
                _index = None
                _metadata = []
                return
            _index = index
            _metadata = items
            _log.info("Loaded FAISS index vectors=%s dim=%s", index.ntotal, index.d)
        except Exception:
            _log.exception("Failed to load FAISS index")
            _index = None
            _metadata = []


def save_vector_index() -> None:
    """Persist current in-memory index and metadata."""
    global _index, _metadata
    with _lock:
        if _index is None:
            return
        idx_path, meta_path = _paths()
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(_index, str(idx_path))
        payload = {"dimension": _index.d, "items": _metadata}
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=0)


def search_vectors(query: str) -> list[dict[str, Any]]:
    """Semantic search; adds vector_similarity in [0, 1] (cosine-like via normalized IP)."""
    settings = get_settings()
    with _lock:
        index = _index
        meta = list(_metadata)
    if index is None or index.ntotal == 0 or not meta:
        return []
    try:
        raw = embed_text(query)
    except Exception:
        _log.exception("Embedding query failed")
        return []
    vec = l2_normalize(raw).astype(np.float32).reshape(1, -1)
    faiss.normalize_L2(vec)
    k = min(settings.vector_search_top_k, index.ntotal)
    scores, indices = index.search(vec, k)
    out: list[dict[str, Any]] = []
    for rank in range(k):
        idx = int(indices[0][rank])
        if idx < 0 or idx >= len(meta):
            continue
        sim = float(scores[0][rank])
        # Normalized cosine similarity is in [-1, 1] for L2-normalized IP
        norm = max(0.0, min(1.0, (sim + 1.0) / 2.0))
        row = {**meta[idx], "vector_similarity": norm}
        out.append(row)
    return out


def rebuild_index(embeddings: list[list[float]], items: list[dict[str, Any]]) -> None:
    """Replace in-memory index and persist (used by ingest / offline jobs)."""
    global _index, _metadata
    if not embeddings or len(embeddings) != len(items):
        raise ValueError("embeddings and items must be non-empty and same length")
    arr = np.array(embeddings, dtype=np.float32)
    faiss.normalize_L2(arr)
    d = arr.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(arr)
    with _lock:
        _index = index
        _metadata = list(items)
    save_vector_index()
    _log.info("Rebuilt FAISS index with %s vectors", index.ntotal)
