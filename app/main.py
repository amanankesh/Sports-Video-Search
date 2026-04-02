"""FastAPI entry: lifespan wiring, CORS, routers, and safe handling of ``HTTPException``."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db.base import Base
from app.db.session import engine
from app.logging_config import configure_logging
from app.routes.health import router as health_router
from app.routes.search import router as search_router
from app.services.vertex_ai_client import ensure_vertex_initialized

_log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: logging, settings, Vertex init, FAISS load, optional ``create_all``."""
    configure_logging()
    get_settings()
    ensure_vertex_initialized()
    from app.db.vector_store import load_vector_index

    load_vector_index()
    if get_settings().create_tables_on_startup:
        Base.metadata.create_all(bind=engine)
        _log.info("SQLAlchemy metadata synced (create_tables_on_startup=true)")
    yield


app = FastAPI(
    title="Sports Video Search API",
    description="Conversational search over sports clips with Vertex AI and hybrid retrieval.",
    version="1.0.0",
    lifespan=lifespan,
)

_settings = get_settings()
_origins = _settings.cors_origin_list()
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

app.include_router(health_router)
app.include_router(search_router, prefix="/v1")
app.include_router(search_router)  # backward compatible /search


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # Preserve FastAPI HTTPException bodies; log and mask everything else as 500.
    if isinstance(exc, HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content=jsonable_encoder({"detail": exc.detail}),
        )
    _log.exception("Unhandled error path=%s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )
