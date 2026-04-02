"""Pydantic models: API types, nested cricket query parse result, and Vertex JSON response schema.

``CricketQueryFacets`` mirrors the contract in ``prompt/query_parser_prompt.txt``; action tokens
must match ``ALLOWED_CRICKET_ACTIONS`` after normalization.
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Strict cricket video action taxonomy (snake_case) for entities.players[].actions[].type
ALLOWED_CRICKET_ACTIONS = frozenset(
    {
        "cover_drive",
        "straight_drive",
        "pull_shot",
        "hook_shot",
        "cut_shot",
        "sweep",
        "reverse_sweep",
        "flick",
        "lofted_shot",
        "six",
        "four",
        "defensive_shot",
        "leave",
        "yorker",
        "bouncer",
        "slower_ball",
        "inswing",
        "outswing",
        "spin_delivery",
        "googly",
        "doosra",
        "wicket",
        "lbw",
        "bowled",
        "caught",
        "stumping",
        "run_out_assist",
        "run_out",
        "boundary_save",
        "throw",
        "catch",
        "dive_stop",
        "out_signal",
        "not_out_signal",
        "wide_signal",
        "no_ball_signal",
        "third_umpire_decision",
        "celebration",
        "crowd_cheer",
        "crowd_silence",
        "replay",
        "highlight_moment",
    }
)

ALLOWED_PLAYER_ROLES = frozenset(
    {"batsman", "bowler", "fielder", "wicketkeeper", "umpire", ""}
)


def _normalize_action_token(v: Any) -> str:
    """Map LLM output to a known taxonomy token, or empty string if unknown."""
    v = "" if v is None else str(v).strip()
    if not v:
        return ""
    if v in ALLOWED_CRICKET_ACTIONS:
        return v
    candidate = v.lower().replace(" ", "_").replace("-", "_")
    if candidate in ALLOWED_CRICKET_ACTIONS:
        return candidate
    return ""


class ClipResult(BaseModel):
    """Shape of one hit in search results (documentation / optional response validation)."""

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


class PlayerAction(BaseModel):
    """Single action mention for a player (type should be taxonomy token when possible)."""

    model_config = ConfigDict(extra="ignore")

    type: str = ""
    modifier: str = ""
    object: str = ""
    outcome: str = ""

    @field_validator("type", mode="before")
    @classmethod
    def _action_type(cls, v: Any) -> str:
        return _normalize_action_token(v)

    @field_validator("modifier", "object", "outcome", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()


class PlayerEntity(BaseModel):
    """One person mentioned in the query with optional team, role, and action list."""

    model_config = ConfigDict(extra="ignore")

    name: str = ""
    role: str = ""
    team: str = ""
    actions: list[PlayerAction] = Field(default_factory=list)
    position: str = ""

    @field_validator("name", "team", "position", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()

    @field_validator("role", mode="before")
    @classmethod
    def _role(cls, v: Any) -> str:
        s = "" if v is None else str(v).strip().lower()
        if "|" in s:
            s = s.split("|")[0].strip()
        if s in ALLOWED_PLAYER_ROLES:
            return s
        return ""


class BallEntity(BaseModel):
    """Delivery attributes (e.g. line, length) when the query references the ball."""

    model_config = ConfigDict(extra="ignore")

    type: str = ""
    line: str = ""
    length: str = ""

    @field_validator("type", "line", "length", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()


class MatchContextEntity(BaseModel):
    """Scoreboard or phase hints (powerplay, death overs, etc.)."""

    model_config = ConfigDict(extra="ignore")

    over: str = ""
    runs: str = ""
    wickets: str = ""
    phase: str = ""

    @field_validator("over", "runs", "wickets", "phase", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()


class Entities(BaseModel):
    """All entity slots filled by the parser (players, ball, match situation)."""

    model_config = ConfigDict(extra="ignore")

    players: list[PlayerEntity] = Field(default_factory=list)
    ball: BallEntity = Field(default_factory=BallEntity)
    match_context: MatchContextEntity = Field(default_factory=MatchContextEntity)


class Filters(BaseModel):
    """Non-entity constraints: time, event/tournament class, video style."""

    model_config = ConfigDict(extra="ignore")

    time_range: str = ""
    event_type: str = ""
    video_type: str = ""

    @field_validator("time_range", "event_type", "video_type", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()


class CricketQueryFacets(BaseModel):
    """Nested cricket parse result (Vertex LLM + prompt/query_parser_prompt.txt)."""

    model_config = ConfigDict(extra="ignore")

    intent: str = ""
    entities: Entities = Field(default_factory=Entities)
    filters: Filters = Field(default_factory=Filters)

    @field_validator("intent", mode="before")
    @classmethod
    def _intent(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()

    def to_parsed_dict(self, raw: str) -> dict[str, Any]:
        """Serialize for JSON plus ``raw`` (HTTP query string for embedding search, not LLM echo)."""
        out = self.model_dump(mode="json")
        out["raw"] = raw
        return out


ParsedQuery = CricketQueryFacets


class SearchResponse(BaseModel):
    query: str
    parsed: dict[str, Any]
    results: list[dict[str, Any]]
    summary: str


def _action_schema_item() -> dict[str, Any]:
    """Reusable JSON-schema fragment for ``players[].actions[]`` (Vertex ``response_schema``)."""
    return {
        "type": "object",
        "properties": {
            "type": {"type": "string", "description": "Taxonomy token e.g. cover_drive, yorker."},
            "modifier": {"type": "string"},
            "object": {"type": "string"},
            "outcome": {"type": "string"},
        },
        "required": ["type", "modifier", "object", "outcome"],
    }


def cricket_vertex_response_schema() -> dict[str, Any]:
    """OpenAPI-style nested schema passed to ``GenerationConfig(response_schema=...)``."""
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string"},
            "entities": {
                "type": "object",
                "properties": {
                    "players": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "role": {
                                    "type": "string",
                                    "description": "batsman, bowler, fielder, wicketkeeper, or umpire",
                                },
                                "team": {"type": "string"},
                                "actions": {"type": "array", "items": _action_schema_item()},
                                "position": {"type": "string"},
                            },
                            "required": ["name", "role", "team", "actions", "position"],
                        },
                    },
                    "ball": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string"},
                            "line": {"type": "string"},
                            "length": {"type": "string"},
                        },
                        "required": ["type", "line", "length"],
                    },
                    "match_context": {
                        "type": "object",
                        "properties": {
                            "over": {"type": "string"},
                            "runs": {"type": "string"},
                            "wickets": {"type": "string"},
                            "phase": {"type": "string"},
                        },
                        "required": ["over", "runs", "wickets", "phase"],
                    },
                },
                "required": ["players", "ball", "match_context"],
            },
            "filters": {
                "type": "object",
                "properties": {
                    "time_range": {"type": "string"},
                    "event_type": {"type": "string"},
                    "video_type": {"type": "string"},
                },
                "required": ["time_range", "event_type", "video_type"],
            },
        },
        "required": ["intent", "entities", "filters"],
    }
