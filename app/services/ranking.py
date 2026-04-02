"""Score and sort candidates: editorial signals + vector similarity + parser alignment bonus.

Weights in ``compute_score`` are tunable; ``_facet_bonus`` is capped to avoid dominating the base score.
"""
from __future__ import annotations

import re
from typing import Any


def _year_from_time_range(time_range: str) -> int | None:
    if not time_range:
        return None
    m = re.search(r"\b(19|20)\d{2}\b", time_range)
    if not m:
        return None
    try:
        return int(m.group(0))
    except ValueError:
        return None


def _entities(parsed: dict[str, Any]) -> dict[str, Any]:
    e = parsed.get("entities")
    return e if isinstance(e, dict) else {}


def _filters(parsed: dict[str, Any]) -> dict[str, Any]:
    f = parsed.get("filters")
    return f if isinstance(f, dict) else {}


def _facet_bonus(parsed: dict[str, Any], item: dict[str, Any]) -> float:
    """Small boosts when nested parser fields align with clip metadata or free text."""
    bonus = 0.0
    blob = f"{item.get('title', '')} {item.get('description', '')}".lower()
    ip = (item.get("player") or "").lower()
    it = (item.get("team") or "").lower()
    iat = f"{item.get('action_type') or ''}".lower()
    icomp = f"{item.get('competition') or ''}".lower()

    ent = _entities(parsed)
    flt = _filters(parsed)

    for p in ent.get("players") or []:
        if not isinstance(p, dict):
            continue
        n = (p.get("name") or "").strip().lower()
        if len(n) >= 2 and n in ip:
            bonus += 0.12
            break

    for p in ent.get("players") or []:
        if not isinstance(p, dict):
            continue
        t = (p.get("team") or "").strip().lower()
        if len(t) >= 2 and t in it:
            bonus += 0.08
            break

    # At most one action bonus: inner/outer for-else breaks after first taxonomy match
    for p in ent.get("players") or []:
        if not isinstance(p, dict):
            continue
        for a in p.get("actions") or []:
            if not isinstance(a, dict):
                continue
            action = (a.get("type") or "").lower()
            if action:
                human = action.replace("_", " ")
                if action in iat or human in iat:
                    bonus += 0.1
                    break
        else:
            continue
        break

    ev = (flt.get("event_type") or "").strip().lower()
    if len(ev) >= 2 and ev in icomp:
        bonus += 0.06

    vt = (flt.get("video_type") or "").strip().lower()
    if len(vt) >= 2 and vt in blob:
        bonus += 0.04

    py = _year_from_time_range(flt.get("time_range") or "")
    if py is not None and item.get("season_year") is not None:
        try:
            if int(item["season_year"]) == int(py):
                bonus += 0.06
        except (TypeError, ValueError):
            pass

    intent = (parsed.get("intent") or "").strip().lower()
    if len(intent) >= 3 and intent in blob:
        bonus += 0.03

    mc = ent.get("match_context") or {}
    if isinstance(mc, dict):
        for k in ("phase", "over", "runs", "wickets"):
            v = str(mc.get(k) or "").strip().lower()
            if len(v) >= 2 and v in blob:
                bonus += 0.02

    ball = ent.get("ball") or {}
    if isinstance(ball, dict):
        for k in ("type", "line", "length"):
            v = str(ball.get(k) or "").strip().lower()
            if len(v) >= 2 and v in blob:
                bonus += 0.02

    return min(bonus, 0.35)


def compute_score(item: dict[str, Any], parsed_query: dict[str, Any]) -> float:
    """Linear blend of quality signals and similarity, plus facet bonus (final score capped at 1.0)."""
    base = (
        0.28 * float(item.get("action_score", 0) or 0)
        + 0.18 * float(item.get("visual_quality", 0) or 0)
        + 0.18 * float(item.get("context_score", 0) or 0)
        + 0.12 * float(item.get("engagement", 0) or 0)
        + 0.09 * float(item.get("completeness", 0) or 0)
        + 0.15 * float(item.get("vector_similarity", 0) or 0)
    )
    base += _facet_bonus(parsed_query, item)
    return min(base, 1.0)


def rank_results(parsed_query: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mutates each candidate with ``score`` and returns descending sort."""
    for c in candidates:
        c["score"] = compute_score(c, parsed_query)
    return sorted(candidates, key=lambda x: x["score"], reverse=True)
