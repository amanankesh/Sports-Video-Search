from typing import Any


def _facet_bonus(parsed: dict[str, Any], item: dict[str, Any]) -> float:
    bonus = 0.0
    p_player = (parsed.get("player") or "").lower()
    if p_player and (item.get("player") or ""):
        if p_player in (item.get("player") or "").lower():
            bonus += 0.12
    p_team = (parsed.get("team") or "").lower()
    if p_team and (item.get("team") or ""):
        if p_team in (item.get("team") or "").lower():
            bonus += 0.08
    p_sport = (parsed.get("sport") or "").lower()
    if p_sport and (item.get("sport") or ""):
        if p_sport in (item.get("sport") or "").lower():
            bonus += 0.08
    p_action = (parsed.get("action") or "").lower()
    if p_action and (item.get("action_type") or item.get("action") or ""):
        at = f"{item.get('action_type') or ''} {item.get('action') or ''}".lower()
        if p_action in at:
            bonus += 0.1
    py = parsed.get("year")
    if py is not None and item.get("season_year") is not None:
        try:
            if int(item["season_year"]) == int(py):
                bonus += 0.06
        except (TypeError, ValueError):
            pass
    for kw in parsed.get("keywords") or []:
        if not isinstance(kw, str) or len(kw) < 2:
            continue
        blob = f"{item.get('title','')} {item.get('description','')}".lower()
        if kw.lower() in blob:
            bonus += 0.02
    return min(bonus, 0.35)


def compute_score(item: dict[str, Any], parsed_query: dict[str, Any]) -> float:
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
    for c in candidates:
        c["score"] = compute_score(c, parsed_query)
    return sorted(candidates, key=lambda x: x["score"], reverse=True)
