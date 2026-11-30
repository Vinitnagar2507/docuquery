"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for DocuQuery."""

    app_name: str = "DocuQuery"
    environment: str = "development"

    # Storage & Cache (empty = embedded local mode; set URLs for Postgres pgvector + Redis)
    database_url: str = ""
    redis_url: str = ""
    local_db_path: str = str(Path(__file__).resolve().parent.parent / "data" / "docuquery.db")

    # Semantic Cache
    semantic_cache_threshold: float = 0.92
    semantic_cache_ttl_seconds: int = 3600

    # Providers: "local" | "openai" | "gemini"
    llm_provider: str = "local"
    embedding_provider: str = "local"
    embedding_dim: int = 384

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    # Chunking & Hybrid Search
    chunk_size: int = 600
    chunk_overlap: int = 100
    hybrid_top_k: int = 6
    rrf_k: int = 60

    # Sample documents directory
    sample_docs_dir: str = str(Path(__file__).resolve().parent.parent.parent / "sample_docs")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
