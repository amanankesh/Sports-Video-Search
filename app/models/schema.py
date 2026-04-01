from typing import Any, Optional

from pydantic import BaseModel, Field


class ClipResult(BaseModel):
    id: Optional[str] = None
    title: str
    score: float = 0.0
    sport: Optional[str] = None
    player: Optional[str] = None
    team: Optional[str] = None
    action_type: Optional[str] = None
    season_year: Optional[int] = None
    action_score: float = 0.0
    visual_quality: float = 0.0
    context_score: float = 0.0
    engagement: float = 0.0
    completeness: float = 0.0
    vector_similarity: float = 0.0
    source_uri: Optional[str] = None


class ParsedQuery(BaseModel):
    sport: Optional[str] = None
    player: Optional[str] = None
    team: Optional[str] = None
    action: Optional[str] = None
    competition: Optional[str] = None
    year: Optional[int] = None
    intent: Optional[str] = None
    keywords: list[str] = Field(default_factory=list)
    raw: str = ""


class SearchResponse(BaseModel):
    query: str
    parsed: dict[str, Any]
    results: list[dict[str, Any]]
    summary: str
