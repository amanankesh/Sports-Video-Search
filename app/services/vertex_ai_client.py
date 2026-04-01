import logging
from typing import Optional

import vertexai
from vertexai.generative_models import GenerativeModel
from vertexai.language_models import TextEmbeddingModel

from app.config import get_settings

_log = logging.getLogger(__name__)

_initialized = False
_embedding_model: Optional[TextEmbeddingModel] = None
_generative_model: Optional[GenerativeModel] = None


def ensure_vertex_initialized() -> None:
    global _initialized
    if _initialized:
        return
    settings = get_settings()
    if not settings.gcp_project:
        _log.warning(
            "GOOGLE_CLOUD_PROJECT is not set; Vertex AI calls will fail until configured."
        )
        return
    vertexai.init(project=settings.gcp_project, location=settings.vertex_location)
    _initialized = True
    _log.info(
        "Vertex AI initialized project=%s location=%s",
        settings.gcp_project,
        settings.vertex_location,
    )


def get_embedding_model() -> TextEmbeddingModel:
    global _embedding_model
    ensure_vertex_initialized()
    settings = get_settings()
    if _embedding_model is None:
        _embedding_model = TextEmbeddingModel.from_pretrained(settings.vertex_embedding_model)
    return _embedding_model


def get_generative_model() -> GenerativeModel:
    global _generative_model
    ensure_vertex_initialized()
    settings = get_settings()
    if _generative_model is None:
        _generative_model = GenerativeModel(settings.vertex_gemini_model)
    return _generative_model


def vertex_configured() -> bool:
    settings = get_settings()
    return bool(settings.gcp_project)
