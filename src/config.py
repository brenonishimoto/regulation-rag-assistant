"""Application configuration and logging setup."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Google Gemini LLM
    gemini_api_key: str = Field(default="", description="Google Gemini API key.")
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_fallback_model: str = Field(default="")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=512, gt=0)

    # Embeddings & Reranking
    embedding_model: str = Field(default="intfloat/multilingual-e5-small")
    reranker_model: str = Field(default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

    # Storage & Data Paths
    data_dir: Path = Field(default=Path("data/pdfs"))
    storage_dir: Path = Field(default=Path("storage"))
    qdrant_path: Path = Field(default=Path("storage/qdrant"))
    qdrant_collection: str = Field(default="regulations")
    bm25_index_path: Path = Field(default=Path("storage/bm25_index.json"))

    # Chunking
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    # Hybrid Retrieval & Reranking
    vector_top_k: int = Field(default=15, gt=0)
    bm25_top_k: int = Field(default=15, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    rerank_top_k: int = Field(default=15, gt=0)
    final_top_n: int = Field(default=5, gt=0)
    rerank_score_threshold: float = Field(default=-4.0)

    # Query Cache
    query_cache_enabled: bool = Field(default=True)
    query_cache_path: Path = Field(default=Path("storage/query_cache.json"))
    query_cache_max_entries: int = Field(default=500, gt=0)

    # API & Logging
    log_level: str = Field(default="INFO")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, gt=0, le=65535)

    @model_validator(mode="after")
    def validate_chunk_bounds(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})."
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


def configure_logging(level: str | None = None) -> None:
    """Configure standard Python logging with a clean structured-like format."""
    resolved_level = (level or get_settings().log_level).upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        root_logger.setLevel(numeric_level)
