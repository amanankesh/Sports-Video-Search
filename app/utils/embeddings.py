"""Vertex AI text embeddings and helpers for FAISS (L2-normalized cosine via inner product)."""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from app.services.vertex_ai_client import get_embedding_model, vertex_configured

_log = logging.getLogger(__name__)


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Batch embed for ingest and query using Vertex AI text embeddings."""
    if not texts:
        return []
    if not vertex_configured():
        raise RuntimeError(
            "GOOGLE_CLOUD_PROJECT is required for Vertex AI embeddings. "
            "Set it (and ADC / service account) before calling embed_texts."
        )
    model = get_embedding_model()
    out: list[list[float]] = []
    # Vertex batch limits — chunk conservatively
    batch_size = 5
    for i in range(0, len(texts), batch_size):
        chunk = list(texts[i : i + batch_size])
        embeddings = model.get_embeddings(chunk)
        for emb in embeddings:
            out.append(list(emb.values))
    return out


def embed_text(text: str) -> list[float]:
    """Single-string convenience wrapper around ``embed_texts``."""
    return embed_texts([text])[0]


def l2_normalize(vec: list[float]) -> np.ndarray:
    """Unit vector for cosine similarity as dot product after ``faiss.normalize_L2``."""
    a = np.array(vec, dtype=np.float32)
    n = np.linalg.norm(a)
    if n == 0:
        return a
    return a / n
