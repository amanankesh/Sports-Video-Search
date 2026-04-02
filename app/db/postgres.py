"""Structured clip retrieval: maps nested parser output (``entities`` / ``filters``) to SQL filters on ``Clip``.

When no facet is strong enough to narrow results, returns an empty list so the hybrid
pipeline relies on FAISS only (see ``_has_structured_facets``).
"""
from __future__ import annotations

import logging
import re
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.orm import Clip
from app.db.session import SessionLocal

_log = logging.getLogger(__name__)


def _clip_to_dict(row: Clip) -> dict[str, Any]:
    """ORM row → plain dict for ranking / FAISS metadata (``vector_similarity`` filled later)."""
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


def _year_from_time_range(time_range: str) -> int | None:
    """Extract first 4-digit year from free-text (e.g. ``IPL 2023`` → ``2023``)."""
    if not time_range or not isinstance(time_range, str):
        return None
    m = re.search(r"\b(19|20)\d{2}\b", time_range)
    if not m:
        return None
    try:
        return int(m.group(0))
    except ValueError:
        return None


def _entities(parsed_query: dict[str, Any]) -> dict[str, Any]:
    """Safe access to ``parsed_query['entities']``."""
    e = parsed_query.get("entities")
    return e if isinstance(e, dict) else {}


def _filters(parsed_query: dict[str, Any]) -> dict[str, Any]:
    """Safe access to ``parsed_query['filters']``."""
    f = parsed_query.get("filters")
    return f if isinstance(f, dict) else {}


def _player_names(entities: dict[str, Any]) -> list[str]:
    """Collect non-empty ``name`` fields from ``entities.players``."""
    out: list[str] = []
    for p in entities.get("players") or []:
        if not isinstance(p, dict):
            continue
        n = (p.get("name") or "").strip()
        if n:
            out.append(n)
    return out


def _player_teams(entities: dict[str, Any]) -> list[str]:
    """Distinct non-empty ``team`` values from ``entities.players``."""
    out: list[str] = []
    for p in entities.get("players") or []:
        if not isinstance(p, dict):
            continue
        t = (p.get("team") or "").strip()
        if t and t not in out:
            out.append(t)
    return out


def _action_types(entities: dict[str, Any]) -> list[str]:
    """Distinct taxonomy tokens from ``entities.players[].actions[].type``."""
    out: list[str] = []
    for p in entities.get("players") or []:
        if not isinstance(p, dict):
            continue
        for a in p.get("actions") or []:
            if not isinstance(a, dict):
                continue
            t = (a.get("type") or "").strip()
            if t and t not in out:
                out.append(t)
    return out


def _has_structured_facets(parsed_query: dict[str, Any]) -> bool:
    """True if we should run SQL filters (avoids full-table scans on empty facets)."""
    ent = _entities(parsed_query)
    flt = _filters(parsed_query)

    if _player_names(ent):
        return True
    if _player_teams(ent):
        return True
    if _action_types(ent):
        return True
    if _year_from_time_range(flt.get("time_range") or ""):
        return True
    if (flt.get("event_type") or "").strip():
        return True
    if (flt.get("video_type") or "").strip():
        return True

    mc = ent.get("match_context") or {}
    if isinstance(mc, dict) and any(
        str(mc.get(k) or "").strip() for k in ("over", "runs", "wickets", "phase")
    ):
        return True

    ball = ent.get("ball") or {}
    if isinstance(ball, dict) and any(
        str(ball.get(k) or "").strip() for k in ("type", "line", "length")
    ):
        return True

    return False


def fetch_metadata(parsed_query: dict[str, Any], session: Session | None = None) -> list[dict[str, Any]]:
    """Return clips matching parser facets (cricket-only, ILIKE/OR, capped by ``vector_search_top_k``).

    ``session`` allows reuse inside a larger transaction; otherwise opens a short-lived session.
    """
    if not _has_structured_facets(parsed_query):
        return []

    ent = _entities(parsed_query)
    flt = _filters(parsed_query)

    own_session = session is None
    db = session or SessionLocal()
    try:
        stmt = select(Clip)
        stmt = stmt.where(Clip.sport.ilike("%cricket%"))

        names = _player_names(ent)
        if names:
            stmt = stmt.where(or_(*[Clip.player.ilike(f"%{n}%") for n in names]))

        teams = _player_teams(ent)
        if teams:
            stmt = stmt.where(or_(*[Clip.team.ilike(f"%{t}%") for t in teams]))

        actions = _action_types(ent)
        if actions:
            # DB may store human text ("cover drive") or snake_case ("cover_drive")
            or_parts = []
            for action in actions:
                human = action.replace("_", " ")
                or_parts.append(Clip.action_type.ilike(f"%{action}%"))
                or_parts.append(Clip.action_type.ilike(f"%{human}%"))
            stmt = stmt.where(or_(*or_parts))

        ev = (flt.get("event_type") or "").strip()
        if ev:
            # Tournament names often land in competition; also match title/description for sparse rows
            stmt = stmt.where(
                or_(
                    Clip.competition.ilike(f"%{ev}%"),
                    Clip.title.ilike(f"%{ev}%"),
                    Clip.description.ilike(f"%{ev}%"),
                )
            )

        y = _year_from_time_range(flt.get("time_range") or "")
        if y is not None:
            stmt = stmt.where(Clip.season_year == y)

        settings = get_settings()
        stmt = stmt.limit(settings.vector_search_top_k)
        rows = list(db.scalars(stmt).all())
        if not rows:
            _log.debug("Structured filters returned no rows; caller may rely on vector search.")
        return [_clip_to_dict(r) for r in rows]
    finally:
        if own_session:
            db.close()
