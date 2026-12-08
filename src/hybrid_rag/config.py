"""Typed runtime configuration loaded from environment variables or `.env`."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for ingestion, retrieval, generation, and observability."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    data_dir: Path = Field(default=Path("./data/store"))

    # Embeddings
    embedding_provider: Literal["local_hash", "sentence_transformers", "openai"] = "local_hash"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, ge=32, le=4096)

    # Vector store
    vector_store_backend: Literal["qdrant_memory", "qdrant_remote", "numpy"] = "qdrant_memory"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "hybrid_rag_chunks"

    # Chunking
    chunk_size: int = Field(default=600, ge=100, le=8000)
    chunk_overlap: int = Field(default=100, ge=0, le=2000)

    # Retrieval & RRF Fusion
    sparse_top_k: int = Field(default=15, ge=1, le=100)
    dense_top_k: int = Field(default=15, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=500)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    sparse_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    rerank_top_k: int = Field(default=5, ge=1, le=50)

    # Reranker
    reranker_provider: Literal["lexical", "cross_encoder", "none"] = "lexical"
    reranker_model: str = "BAAI/bge-reranker-base"

    # LLM Generation
    llm_provider: Literal["extractive", "openai", "ollama"] = "extractive"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=30.0, ge=1.0, le=180.0)

    # Guardrails
    min_grounding_score: float = Field(default=0.20, ge=0.0, le=1.0)
    min_retrieval_score: float = Field(default=0.005, ge=0.0, le=1.0)


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
