"""LLM-based cricket query parsing: loads prompt from disk, calls Vertex Gemini, validates nested JSON.

The API response includes a top-level ``raw`` string (original user query) for vector search;
the LLM fills ``intent``, ``entities``, and ``filters`` per ``prompt/query_parser_prompt.txt``.
"""
from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from vertexai.generative_models import GenerationConfig

from app.config import get_settings
from app.models.schema import CricketQueryFacets, cricket_vertex_response_schema
from app.services.vertex_ai_client import get_generative_model, vertex_configured

_log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_PROMPT_PATH = _REPO_ROOT / "prompt" / "query_parser_prompt.txt"
# Must appear exactly once in the prompt file; replaced with the user’s query text.
_PLACEHOLDER = "<<<USER_QUERY>>>"


def _empty_cricket_parsed(raw: str = "") -> dict[str, Any]:
    """Default parse result when the LLM is skipped or fails (still exposes ``raw`` for FAISS)."""
    return CricketQueryFacets().to_parsed_dict(raw)


@lru_cache
def _load_prompt_template() -> str:
    """Read system prompt once per process (path is repo-root ``prompt/query_parser_prompt.txt``)."""
    path = _DEFAULT_PROMPT_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Query parser prompt not found: {path}. "
            "Create prompt/query_parser_prompt.txt at the repository root."
        )
    return path.read_text(encoding="utf-8")


def _build_llm_prompt(user_query: str) -> str:
    """Substitute the user query into the on-disk template."""
    template = _load_prompt_template()
    if _PLACEHOLDER not in template:
        raise ValueError(
            f"Prompt file must contain the placeholder {_PLACEHOLDER!r} for the user query."
        )
    return template.replace(_PLACEHOLDER, user_query.strip())


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object from model text (tolerates stray prose around it)."""
    text = text.strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("No JSON object in model output")
    return json.loads(m.group())


def _normalize_vertex_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Coerce loosely-typed LLM output into dicts/lists/strings before ``CricketQueryFacets`` validation."""
    if not isinstance(data, dict):
        return {"intent": "", "entities": _empty_entities(), "filters": _empty_filters()}

    intent = "" if data.get("intent") is None else str(data["intent"]).strip()

    ent = data.get("entities")
    if not isinstance(ent, dict):
        ent = {}

    players_raw = ent.get("players")
    if not isinstance(players_raw, list):
        players_raw = []
    norm_players: list[dict[str, Any]] = []
    for p in players_raw:
        if not isinstance(p, dict):
            continue
        actions_raw = p.get("actions")
        if not isinstance(actions_raw, list):
            actions_raw = []
        norm_actions: list[dict[str, Any]] = []
        for a in actions_raw:
            if not isinstance(a, dict):
                continue
            norm_actions.append(
                {
                    "type": str(a.get("type") or "").strip(),
                    "modifier": str(a.get("modifier") or "").strip(),
                    "object": str(a.get("object") or "").strip(),
                    "outcome": str(a.get("outcome") or "").strip(),
                }
            )
        norm_players.append(
            {
                "name": str(p.get("name") or "").strip(),
                "role": str(p.get("role") or "").strip(),
                "team": str(p.get("team") or "").strip(),
                "position": str(p.get("position") or "").strip(),
                "actions": norm_actions,
            }
        )

    ball = ent.get("ball")
    if not isinstance(ball, dict):
        ball = {}
    mc = ent.get("match_context")
    if not isinstance(mc, dict):
        mc = {}

    flt = data.get("filters")
    if not isinstance(flt, dict):
        flt = {}

    return {
        "intent": intent,
        "entities": {
            "players": norm_players,
            "ball": {
                "type": str(ball.get("type") or "").strip(),
                "line": str(ball.get("line") or "").strip(),
                "length": str(ball.get("length") or "").strip(),
            },
            "match_context": {
                "over": str(mc.get("over") or "").strip(),
                "runs": str(mc.get("runs") or "").strip(),
                "wickets": str(mc.get("wickets") or "").strip(),
                "phase": str(mc.get("phase") or "").strip(),
            },
        },
        "filters": {
            "time_range": str(flt.get("time_range") or "").strip(),
            "event_type": str(flt.get("event_type") or "").strip(),
            "video_type": str(flt.get("video_type") or "").strip(),
        },
    }


def _empty_entities() -> dict[str, Any]:
    """Skeleton ``entities`` object for malformed or missing LLM branches."""
    return {
        "players": [],
        "ball": {"type": "", "line": "", "length": ""},
        "match_context": {"over": "", "runs": "", "wickets": "", "phase": ""},
    }


def _empty_filters() -> dict[str, Any]:
    """Skeleton ``filters`` object."""
    return {"time_range": "", "event_type": "", "video_type": ""}


def _coerce_cricket_facets(data: dict[str, Any], raw: str) -> dict[str, Any]:
    """Validate with Pydantic; on failure return empty facets so search can still run."""
    try:
        facets = CricketQueryFacets.model_validate(data)
        return facets.to_parsed_dict(raw)
    except Exception:
        _log.exception("CricketQueryFacets validation failed; returning empty facets")
        return _empty_cricket_parsed(raw)


def _llm_parse(query: str) -> dict[str, Any]:
    """Single Gemini call with JSON mode + response schema, then normalize and validate."""
    model = get_generative_model()
    prompt = _build_llm_prompt(query)
    resp = model.generate_content(
        prompt,
        generation_config=GenerationConfig(
            max_output_tokens=2048,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=cricket_vertex_response_schema(),
        ),
    )
    raw_text = (resp.text or "").strip()
    data = _extract_json_object(raw_text)
    data = _normalize_vertex_payload(data)
    return _coerce_cricket_facets(data, query)


def parse_query(query: str) -> dict[str, Any]:
    """Parse a user query into nested facets + ``raw``.

    Requires ``GOOGLE_CLOUD_PROJECT`` and ``VERTEX_QUERY_PARSER_ENABLED`` for LLM parsing;
    otherwise returns empty structured fields with ``raw`` set for hybrid search.
    """
    q = (query or "").strip()
    if not q:
        return _empty_cricket_parsed("")

    settings = get_settings()
    if not settings.vertex_query_parser_enabled:
        _log.warning("VERTEX_QUERY_PARSER_ENABLED=false; returning empty facets (LLM parse skipped)")
        return _empty_cricket_parsed(q)
    if not vertex_configured():
        _log.warning("GOOGLE_CLOUD_PROJECT not set; returning empty facets (LLM parse unavailable)")
        return _empty_cricket_parsed(q)

    try:
        return _llm_parse(q)
    except Exception:
        _log.exception("LLM query parse failed; returning empty facets")
        return _empty_cricket_parsed(q)
