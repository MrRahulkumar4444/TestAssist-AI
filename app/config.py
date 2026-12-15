"""Application configuration managed via Pydantic settings and environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "TechAssist AI"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # LLM Provider
    llm_provider: Literal["gemini", "fallback"] = "gemini"
    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model: str = "gemini-2.5-flash"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1024, ge=128, le=8192)

    # Embeddings & Vector Store
    embedding_model: str = "all-MiniLM-L6-v2"
    use_local_hash_embeddings: bool = False
    chroma_persist_dir: Path = Path("./data/chroma_db")
    chroma_collection_name: str = "techassist_docs"
    documents_dir: Path = Path("./data/documents")
    analytics_db_path: Path = Path("./data/analytics.db")
    log_dir: Path = Path("./data/logs")

    # Chunking & Retrieval
    chunk_size: int = Field(default=700, ge=150, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.42, ge=0.0, le=1.0)
    hybrid_search_alpha: float = Field(default=0.70, ge=0.0, le=1.0)
    enable_reranking: bool = True
    enable_query_rewriting: bool = True
    enable_cache: bool = True
    cache_max_size: int = Field(default=256, ge=16, le=4096)

    # Frontend
    backend_url: str = "http://127.0.0.1:8000"

    def ensure_directories(self) -> None:
        """Create required data and log directories if they do not exist."""
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.analytics_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def has_gemini_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        if self.gemini_api_key is None:
            return False
        return bool(self.gemini_api_key.get_secret_value().strip())

    def safe_dict(self) -> dict[str, Any]:
        """Return configuration dictionary with secrets masked."""
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "log_level": self.log_level,
            "llm_provider": self.llm_provider,
            "gemini_api_key_configured": self.has_gemini_key(),
            "gemini_model": self.gemini_model,
            "llm_temperature": self.llm_temperature,
            "llm_max_tokens": self.llm_max_tokens,
            "embedding_model": self.embedding_model,
            "use_local_hash_embeddings": self.use_local_hash_embeddings,
            "chroma_persist_dir": str(self.chroma_persist_dir),
            "chroma_collection_name": self.chroma_collection_name,
            "documents_dir": str(self.documents_dir),
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "hybrid_search_alpha": self.hybrid_search_alpha,
            "enable_reranking": self.enable_reranking,
            "enable_query_rewriting": self.enable_query_rewriting,
            "enable_cache": self.enable_cache,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance and ensure directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
