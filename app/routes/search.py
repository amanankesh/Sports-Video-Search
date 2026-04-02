"""Search HTTP API: parse → retrieve → rank → summarize."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query

from app.services.llm import generate_response
from app.services.query_parser import parse_query
from app.services.ranking import rank_results
from app.services.retrieval import retrieve_candidates

router = APIRouter(tags=["search"])
_log = logging.getLogger(__name__)


@router.get("/search")
def search(q: str = Query(..., min_length=1, max_length=2000, description="Natural language query")):
    """Run the full search pipeline; returns structured ``parsed`` for debugging/transparency."""
    try:
        parsed = parse_query(q)
        candidates = retrieve_candidates(parsed)
        ranked = rank_results(parsed, candidates)
        summary = generate_response(q, ranked[:5])
        return {"query": q, "parsed": parsed, "results": ranked[:10], "summary": summary}
    except HTTPException:
        raise
    except Exception:
        _log.exception("Search failed")
        raise HTTPException(status_code=500, detail="Search failed") from None
