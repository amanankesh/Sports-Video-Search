import json
import logging
import re
from typing import Any

from app.config import get_settings
from vertexai.generative_models import GenerationConfig

from app.services.vertex_ai_client import get_generative_model, vertex_configured

_log = logging.getLogger(__name__)


def _rule_based_parse(query: str) -> dict[str, Any]:
    q = query.lower()
    return {
        "sport": "cricket" if "cricket" in q else ("soccer" if "soccer" in q or "football" in q else None),
        "player": "kohli" if "kohli" in q else None,
        "team": None,
        "action": "cover drive" if "cover drive" in q else None,
        "competition": None,
        "year": int(y) if (y := _extract_year(query)) is not None else None,
        "intent": "best" if "best" in q else ("highlights" if "highlight" in q else None),
        "keywords": [],
        "raw": query,
    }


def _extract_year(text: str) -> int | None:
    m = re.search(r"\b(19|20)\d{2}\b", text)
    if not m:
        return None
    try:
        return int(m.group(0))
    except ValueError:
        return None


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("No JSON object in model output")
    return json.loads(m.group())


def _vertex_parse(query: str) -> dict[str, Any]:
    model = get_generative_model()
    prompt = f"""You extract structured search facets for a sports video archive (matches, highlights, replays).

Return a single JSON object only (no markdown fences). Schema:
- sport: string or null (e.g. cricket, soccer, basketball, tennis)
- player: string or null
- team: string or null
- action: string or null (e.g. cover drive, slam dunk, penalty kick)
- competition: string or null (e.g. IPL, NBA, Premier League)
- year: integer or null (season / calendar year mentioned)
- intent: string or null (e.g. best, highlights, winning moment, defensive play)
- keywords: array of short strings (extra salient tokens from the query)

User query: {query!r}
"""
    resp = model.generate_content(
        prompt,
        generation_config=GenerationConfig(
            max_output_tokens=256,
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )
    raw = (resp.text or "").strip()
    data = _extract_json_object(raw)
    data["raw"] = query
    # Normalize types
    if data.get("year") is not None:
        try:
            data["year"] = int(data["year"])
        except (TypeError, ValueError):
            data["year"] = None
    if not isinstance(data.get("keywords"), list):
        data["keywords"] = []
    return data


def parse_query(query: str) -> dict[str, Any]:
    """LLM-first facet extraction with Vertex Gemini; falls back to rules if disabled or on error."""
    settings = get_settings()
    q = (query or "").strip()
    if not q:
        return {
            "sport": None,
            "player": None,
            "team": None,
            "action": None,
            "competition": None,
            "year": None,
            "intent": None,
            "keywords": [],
            "raw": "",
        }

    if (
        settings.vertex_query_parser_enabled
        and vertex_configured()
    ):
        try:
            return _vertex_parse(q)
        except Exception:
            _log.exception("Vertex query parse failed; using rule-based parser")

    return _rule_based_parse(q)
