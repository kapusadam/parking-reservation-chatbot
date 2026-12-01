"""Application settings loaded from environment variables / `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True)

    # --- LLM ---------------------------------------------------------------------------------
    # "auto" picks Azure if AZURE_OPENAI_ENDPOINT is set, OpenAI if OPENAI_API_KEY is set, otherwise
    # runs without an LLM (rule-based fallbacks).
    llm_provider: Literal["auto", "azure", "openai", "none"] = "auto"
    llm_temperature: float | None = None
    llm_timeout_seconds: float = 30.0

    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None

    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # --- Embeddings / vector store -----------------------------------------------------------
    embeddings_provider: Literal["auto", "azure", "openai", "fastembed", "hash"] = "auto"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    vector_store: Literal["auto", "weaviate", "memory"] = "auto"
    weaviate_host: str = "localhost"
    weaviate_http_port: int = 8080
    weaviate_grpc_port: int = 50051
    weaviate_api_key: str | None = None
    weaviate_collection: str = "ParkingKnowledge"
    retrieval_k: int = 4
    chunk_size: int = 700
    chunk_overlap: int = 80

    # --- Storage -----------------------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    var_dir: Path = PROJECT_ROOT / "var"
    sqlite_path: Path | None = None
    checkpoint_path: Path | None = None
    admin_db_path: Path | None = None
    reservations_file: Path | None = None

    # --- Guardrails --------------------------------------------------------------------------
    guardrails_use_nlp: bool = True
    spacy_model: str = "en_core_web_sm"
    # Business contact data and brand/place names that are public on purpose and must not be redacted.
    public_contacts: list[str] = Field(
        default_factory=lambda: [
            "+48 22 555 0100",
            "info@citypark-central.example",
            "support@citypark-central.example",
            "ParkBot",
            "CityPark Central",
            "City Gallery",
            "Central Station",
            "Dworzec Centralny",
            "Apple Pay",
            "Google Pay",
        ]
    )

    # --- Admin / human-in-the-loop -----------------------------------------------------------
    admin_api_key: str = ""
    admin_webhook_url: str | None = None

    # --- MCP server --------------------------------------------------------------------------
    recorder: Literal["auto", "mcp-http", "mcp-inprocess", "local"] = "auto"
    mcp_server_url: str | None = None
    mcp_auth_token: str = ""
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765
    # HTTP requests per client IP per minute (one tool call = ~2 requests: protocol probe + call).
    mcp_rate_limit_per_minute: int = 600
    mcp_allowed_hosts: list[str] = Field(default_factory=list)

    api_host: str = "127.0.0.1"
    api_port: int = 8000

    @property
    def static_data_dir(self) -> Path:
        return self.data_dir / "static"

    def path(self, name: str) -> Path:
        defaults = {
            "sqlite_path": "parking.db",
            "checkpoint_path": "checkpoints.db",
            "admin_db_path": "admin_requests.db",
            "reservations_file": "confirmed_reservations.txt",
        }
        value = getattr(self, name)
        result = Path(value) if value else self.var_dir / defaults[name]
        result.parent.mkdir(parents=True, exist_ok=True)
        return result

    def resolved_llm_provider(self) -> str:
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.azure_openai_endpoint and self.azure_openai_api_key and self.azure_openai_chat_deployment:
            return "azure"
        if self.openai_api_key:
            return "openai"
        return "none"

    def resolved_embeddings_provider(self) -> str:
        if self.embeddings_provider != "auto":
            return self.embeddings_provider
        if self.azure_openai_endpoint and self.azure_openai_api_key and self.azure_openai_embedding_deployment:
            return "azure"
        if self.openai_api_key:
            return "openai"
        try:
            import fastembed  # noqa: F401

            return "fastembed"
        except ImportError:
            return "hash"


@lru_cache
def get_settings() -> Settings:
    return Settings()
