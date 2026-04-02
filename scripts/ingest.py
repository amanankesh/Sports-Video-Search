"""
Build / refresh the FAISS index from clip rows in PostgreSQL.

Run from repo root:
  PYTHONPATH=. python scripts/ingest.py
  PYTHONPATH=. python scripts/ingest.py --seed              # demo rows (if DB empty)
  PYTHONPATH=. python scripts/ingest.py --from-input        # register videos under ./input
  PYTHONPATH=. python scripts/ingest.py --from-input --seed # both, then index

Put source videos in the **input** folder (see VIDEO_INPUT_DIR / ./input). Supported extensions:
.mp4, .mov, .mkv, .webm, .avi, .m4v, .mpeg, .mpg (recursive scan).

Requires: DATABASE_URL, GOOGLE_CLOUD_PROJECT, ADC for Vertex embeddings (for embeddings only).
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

_VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg"})


def _resolve_video_input_dir() -> Path:
    """Absolute path to ``VIDEO_INPUT_DIR`` (relative paths are resolved from repo root)."""
    from app.config import get_settings

    p = Path(get_settings().video_input_dir)
    if p.is_absolute():
        return p.resolve()
    return (_ROOT / p).resolve()


def _human_title(stem: str) -> str:
    """Filename stem → display title (bounded to ORM column length)."""
    t = stem.replace("_", " ").replace("-", " ").strip()
    return (t[:512] if t else "clip")[:512]


def sync_clips_from_input_folder() -> tuple[int, int]:
    """Create Clip rows for videos under VIDEO_INPUT_DIR. Skips files already registered (same file URI)."""
    from sqlalchemy import select

    from app.db.orm import Clip
    from app.db.session import SessionLocal

    input_dir = _resolve_video_input_dir()
    if not input_dir.is_dir():
        _log.warning("VIDEO_INPUT_DIR is not a directory: %s — create it or set VIDEO_INPUT_DIR.", input_dir)
        return (0, 0)

    db = SessionLocal()
    added = 0
    skipped = 0
    try:
        files = sorted(
            p
            for p in input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in _VIDEO_SUFFIXES
        )
        for path in files:
            # Dedupe re-ingest: same file URI means same row
            uri = path.resolve().as_uri()
            existing = db.scalar(select(Clip).where(Clip.source_uri == uri))
            if existing:
                skipped += 1
                continue
            try:
                rel = path.relative_to(input_dir)
            except ValueError:
                rel = Path(path.name)
            title = _human_title(path.stem)
            description = f"Cricket clip from local file (input folder): {rel.as_posix()}"
            db.add(
                Clip(
                    title=title,
                    description=description,
                    sport="cricket",
                    player=None,
                    team=None,
                    competition=None,
                    season_year=None,
                    action_type=None,
                    action_score=0.5,
                    visual_quality=0.5,
                    context_score=0.5,
                    engagement=0.5,
                    completeness=0.5,
                    source_uri=uri,
                )
            )
            added += 1
        if added:
            db.commit()
            _log.info(
                "Registered %s new video(s) from %s (%s already in database)",
                added,
                input_dir,
                skipped,
            )
        else:
            db.rollback()
            if files:
                _log.info("No new videos added; %s file(s) already in database (%s)", len(files), input_dir)
            else:
                _log.info("No video files found under %s", input_dir)
        return (added, skipped)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _seed_demo_clips() -> int:
    """Insert demo rows only when ``clips`` is empty (idempotent for non-empty DB)."""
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
    """Clip ORM row → metadata dict stored alongside FAISS row id."""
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
    """Text blob sent to Vertex for one vector per clip (keep in sync with search semantics)."""
    parts = [row.title or "", row.description or "", row.sport or "", row.player or "", row.action_type or ""]
    return " ".join(p for p in parts if p).strip() or (row.title or "clip")


def ingest(*, seed: bool = False, from_input: bool = False) -> None:
    """Optional seed/input registration, then embed all clips and write FAISS + sidecar."""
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
        if from_input:
            sync_clips_from_input_folder()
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
    p.add_argument(
        "--from-input",
        action="store_true",
        help="Register video files from VIDEO_INPUT_DIR (default ./input) then index",
    )
    args = p.parse_args()
    ingest(seed=args.seed, from_input=args.from_input)


if __name__ == "__main__":
    main()
