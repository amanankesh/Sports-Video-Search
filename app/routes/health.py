"""Kubernetes-style liveness and readiness (DB ping + Vertex config flag)."""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config import get_settings
from app.db.session import engine
from app.services.vertex_ai_client import vertex_configured

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness")
def health():
    return {"status": "ok"}


@router.get("/ready", summary="Readiness (database)")
def ready():
    settings = get_settings()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "database": "unreachable"},
        )
    return {
        "status": "ready",
        "database": "ok",
        "vertex_configured": vertex_configured(),
        "environment": settings.environment,
    }
