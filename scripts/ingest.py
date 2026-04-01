"""
Build / refresh the FAISS index from clip rows in PostgreSQL.

Run from repo root:
  PYTHONPATH=. python scripts/ingest.py
  PYTHONPATH=. python scripts/ingest.py --seed   # insert demo cricket clips first

Requires: DATABASE_URL, GOOGLE_CLOUD_PROJECT, ADC for Vertex embeddings.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow `python scripts/ingest.py` without installing as package
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
_log = logging.getLogger("ingest")


def _seed_demo_clips() -> int:
    from sqlalchemy import func, select

    from app.db.orm import Clip
    from app.db.session import SessionLocal

    db = SessionLocal()
    try:
        n_existing = db.scalar(select(func.count()).select_from(Clip)) or 0
        if n_existing > 0:
            _log.info("Skip seed: database already has %s clip(s)", n_existing)
            return 0
    finally:
        db.close()

    samples = [
        Clip(
            title="Kohli cover drive — IPL 2023",
            description="Virat Kohli plays a classic cover drive in IPL 2023 group stage.",
            sport="cricket",
            player="Virat Kohli",
            team="RCB",
            competition="IPL",
            season_year=2023,
            action_type="cover drive",
            action_score=0.92,
            visual_quality=0.88,
            context_score=0.9,
            engagement=0.85,
            completeness=0.8,
            source_uri="gs://example-bucket/clips/kohli-cover-2023.mp4",
        ),
        Clip(
            title="Last-over six — T20 finish",
            description="Batter clears long-on for a match-winning six in the final over.",
            sport="cricket",
            player=None,
            team=None,
            competition="T20 International",
            season_year=2023,
            action_type="six",
            action_score=0.95,
            visual_quality=0.82,
            context_score=0.78,
            engagement=0.96,
            completeness=0.75,
            source_uri="gs://example-bucket/clips/t20-finish-six.mp4",
        ),
        Clip(
            title="Soccer free kick goal — top corner",
            description="Direct free kick curls into the top right corner from 22 meters.",
            sport="soccer",
            player=None,
            team=None,
            competition="Champions League",
            season_year=2022,
            action_type="free kick",
            action_score=0.9,
            visual_quality=0.9,
            context_score=0.85,
            engagement=0.91,
            completeness=0.82,
            source_uri="gs://example-bucket/clips/fk-top-corner.mp4",
        ),
    ]
    db = SessionLocal()
    try:
        for row in samples:
            db.add(row)
        db.commit()
        _log.info("Seeded %s demo clips", len(samples))
        return len(samples)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _row_to_index_item(row) -> dict:
    return {
        "id": row.id,
        "title": row.title,
        "description": row.description,
        "sport": row.sport,
        "player": row.player,
        "team": row.team,
        "competition": row.competition,
        "season_year": row.season_year,
        "action_type": row.action_type,
        "action_score": row.action_score or 0.0,
        "visual_quality": row.visual_quality or 0.0,
        "context_score": row.context_score or 0.0,
        "engagement": row.engagement or 0.0,
        "completeness": row.completeness or 0.0,
        "source_uri": row.source_uri,
        "vector_similarity": 0.0,
    }


def _embedding_text(row) -> str:
    parts = [row.title or "", row.description or "", row.sport or "", row.player or "", row.action_type or ""]
    return " ".join(p for p in parts if p).strip() or (row.title or "clip")


def ingest(*, seed: bool = False) -> None:
    from sqlalchemy import select

    from app.db.base import Base
    from app.db.orm import Clip
    from app.db.session import engine, SessionLocal
    from app.db.vector_store import rebuild_index
    from app.services.vertex_ai_client import ensure_vertex_initialized
    from app.utils.embeddings import embed_texts

    ensure_vertex_initialized()
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    try:
        if seed:
            _seed_demo_clips()
        rows = list(db.scalars(select(Clip)).all())
        if not rows:
            _log.warning("No clips in database; nothing to index.")
            return
        texts = [_embedding_text(r) for r in rows]
        _log.info("Embedding %s clips via Vertex AI…", len(texts))
        vectors = embed_texts(texts)
        items = [_row_to_index_item(r) for r in rows]
        rebuild_index(vectors, items)
        _log.info("FAISS index written successfully.")
    finally:
        db.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest clips into FAISS from Postgres")
    p.add_argument("--seed", action="store_true", help="Insert demo sports clips before indexing")
    args = p.parse_args()
    ingest(seed=args.seed)


if __name__ == "__main__":
    main()
