"""Natural-language summary of top search hits via Vertex Gemini (optional if project unset)."""
from __future__ import annotations

import logging

from app.services.vertex_ai_client import get_generative_model, vertex_configured

_log = logging.getLogger(__name__)


def generate_response(query: str, results: list[dict]) -> str:
    """Turn ranked clip metadata into a short answer for the user."""
    if not results:
        return "No matching clips found for this query."

    if not vertex_configured():
        titles = [r.get("title", "") for r in results]
        return (
            f"Top clips (Vertex summary disabled — set GOOGLE_CLOUD_PROJECT): "
            f"{', '.join(titles[:5])}"
        )

    clips = []
    for r in results:
        title = r.get("title", "")
        sport = r.get("sport", "")
        player = r.get("player", "")
        action = r.get("action_type", r.get("action", ""))
        clips.append(f"- {title} | {sport} | {player} | {action}")

    prompt = f"""You are a sports video search assistant. The user asked about sports footage.

User query: {query}

Top retrieved clips (metadata):
{chr(10).join(clips)}

Write a concise 2–4 sentence summary: what these clips likely show, how they relate to the query, and any caveats if metadata is thin. Use neutral, factual tone. Do not invent specific match outcomes or stats not implied by the query or titles."""

    try:
        model = get_generative_model()
        resp = model.generate_content(
            prompt,
            generation_config={"max_output_tokens": 512, "temperature": 0.3},
        )
        text = (resp.text or "").strip()
        return text or "Could not generate a summary."
    except Exception:
        _log.exception("Vertex Gemini summary failed")
        return "Summary temporarily unavailable."
