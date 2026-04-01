from functools import lru_cache
from typing import Literal, Optional

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"

    # Google Cloud / Vertex AI
    gcp_project: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_CLOUD_PROJECT", "GCP_PROJECT"),
    )
    vertex_location: str = Field(default="us-central1", validation_alias="VERTEX_AI_LOCATION")
    vertex_gemini_model: str = "gemini-1.5-flash"
    vertex_embedding_model: str = "text-embedding-004"
    vertex_query_parser_enabled: bool = True

    # PostgreSQL
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/video_search",
        validation_alias="DATABASE_URL",
    )
    create_tables_on_startup: bool = False

    # FAISS persistence (index + metadata JSON sidecar)
    faiss_index_path: str = "./data/faiss.index"
    faiss_metadata_path: str = "./data/faiss_metadata.json"
    vector_search_top_k: int = 50

    # HTTP
    cors_origins: str = ""

    @field_validator("log_level")
    @classmethod
    def uppercase_log_level(cls, v: str) -> str:
        return v.upper()

    def cors_origin_list(self) -> list[str]:
        if not self.cors_origins.strip():
            return []
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
