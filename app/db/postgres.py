import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.orm import Clip
from app.db.session import SessionLocal

_log = logging.getLogger(__name__)


def _clip_to_dict(row: Clip) -> dict[str, Any]:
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


def fetch_metadata(parsed_query: dict[str, Any], session: Session | None = None) -> list[dict[str, Any]]:
    """Structured retrieval from Postgres using optional facets from the query parser."""
    has_structured_facet = any(
        parsed_query.get(k) for k in ("sport", "player", "team", "action", "competition")
    ) or parsed_query.get("year") is not None
    if not has_structured_facet:
        return []

    own_session = session is None
    db = session or SessionLocal()
    try:
        stmt = select(Clip)
        if parsed_query.get("sport"):
            stmt = stmt.where(Clip.sport.ilike(f"%{parsed_query['sport']}%"))
        if parsed_query.get("player"):
            stmt = stmt.where(Clip.player.ilike(f"%{parsed_query['player']}%"))
        if parsed_query.get("team"):
            stmt = stmt.where(Clip.team.ilike(f"%{parsed_query['team']}%"))
        if parsed_query.get("action"):
            stmt = stmt.where(Clip.action_type.ilike(f"%{parsed_query['action']}%"))
        if parsed_query.get("competition"):
            stmt = stmt.where(Clip.competition.ilike(f"%{parsed_query['competition']}%"))
        year = parsed_query.get("year")
        if year is not None:
            try:
                y = int(year)
                stmt = stmt.where(Clip.season_year == y)
            except (TypeError, ValueError):
                pass

        settings = get_settings()
        stmt = stmt.limit(settings.vector_search_top_k)
        rows = list(db.scalars(stmt).all())
        if not rows and any(
            parsed_query.get(k)
            for k in ("sport", "player", "team", "action", "competition", "year")
        ):
            _log.debug("Structured filters returned no rows; caller may rely on vector search.")
        return [_clip_to_dict(r) for r in rows]
    finally:
        if own_session:
            db.close()
