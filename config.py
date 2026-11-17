"""Typed runtime configuration loaded from ``.env`` or the process environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

load_dotenv()

DEFAULT_RERANK_TIMEOUT: float = 15.0
DEFAULT_RETRIEVAL_MAX_RESULTS: int = 10
DOCKER_LOOPBACK_ALIAS_ENV: str = "VANNA_DOCKER_LOOPBACK_ALIAS"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost"}


class ConfigurationError(ValueError):
    """Raised when the runtime environment is incomplete or invalid."""


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if value is None:
        raise ConfigurationError(f"Missing required environment variable: {name}")
    return value.strip()


def _env_int(name: str) -> int:
    value = _required_env(name)
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be an integer") from exc


def _env_float(name: str) -> float:
    value = _required_env(name)
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a number") from exc


def _env_bool(name: str) -> bool:
    value = _required_env(name).lower()
    if value not in {"true", "false"}:
        raise ConfigurationError(
            f"Environment variable {name} must be true or false"
        )
    return value == "true"


@dataclass
class DatabaseConfig:
    """Database connection settings."""

    type: str
    host: str
    port: int
    name: str
    user: str
    password: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "database": self.name,
            "user": self.user,
            "password": self.password,
        }


@dataclass
class LLMConfig:
    """LLM connection settings."""

    model: str
    api_key: str
    base_url: str
    temperature: float


@dataclass
class VectorStoreConfig:
    """ChromaDB storage settings."""

    path: str


@dataclass
class EmbeddingConfig:
    """External Embedding service used to write and query the training store."""

    base_url: str
    model: str
    query_instruction: str
    timeout: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "query_instruction": self.query_instruction,
            "timeout": self.timeout,
        }


@dataclass
class MCPConfig:
    """MCP server settings."""

    host: str
    port: int
    transport: str
    stateless: bool
    json_response: bool
    max_request_body_size: int


@dataclass
class RetrievalConfig:
    """Retrieval and optional Rerank settings."""

    enabled: bool
    rerank_enabled: bool
    rerank_base_url: str
    rerank_api_key: str
    rerank_model: str
    rerank_timeout: float
    max_results: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "rerank_enabled": self.rerank_enabled,
            "rerank_base_url": self.rerank_base_url,
            "rerank_api_key": self.rerank_api_key,
            "rerank_model": self.rerank_model,
            "rerank_timeout": self.rerank_timeout,
            "max_results": self.max_results,
        }


@dataclass
class AppConfig:
    """Complete application configuration."""

    database: DatabaseConfig
    llm: LLMConfig
    vector_store: VectorStoreConfig
    embedding: EmbeddingConfig
    mcp: MCPConfig
    retrieval: RetrievalConfig


def _rewrite_loopback_url(url: str) -> str:
    """Point loopback Embedding and Rerank URLs at the Docker host when asked.

    The alias is set by compose. Host processes leave it unset and keep
    ``127.0.0.1``. Non-loopback URLs are unchanged.
    """
    alias = os.getenv(DOCKER_LOOPBACK_ALIAS_ENV, "").strip()
    if not alias:
        return url
    parts = urlsplit(url)
    if parts.hostname not in _LOOPBACK_HOSTS:
        return url
    port = f":{parts.port}" if parts.port is not None else ""
    return urlunsplit(parts._replace(netloc=f"{alias}{port}"))


def load_config() -> AppConfig:
    """Load the complete application configuration from the runtime environment."""
    database = DatabaseConfig(
        type=_required_env("DB_TYPE"),
        host=_required_env("DB_HOST"),
        port=_env_int("DB_PORT"),
        name=_required_env("DB_NAME"),
        user=_required_env("DB_USER"),
        password=_required_env("DB_PASSWORD"),
    )
    llm = LLMConfig(
        model=_required_env("LLM_MODEL"),
        api_key=_required_env("OPENAI_API_KEY"),
        base_url=_required_env("LLM_BASE_URL"),
        temperature=_env_float("LLM_TEMPERATURE"),
    )
    vector_store = VectorStoreConfig(path=_required_env("CHROMADB_PATH"))
    embedding = EmbeddingConfig(
        base_url=_rewrite_loopback_url(_required_env("EMBEDDING_BASE_URL")),
        model=_required_env("EMBEDDING_MODEL"),
        query_instruction=_required_env("EMBEDDING_QUERY_INSTRUCTION"),
        timeout=_env_float("EMBEDDING_TIMEOUT"),
    )
    retrieval = RetrievalConfig(
        enabled=_env_bool("RETRIEVAL_ENABLED"),
        rerank_enabled=_env_bool("RERANK_ENABLED"),
        rerank_base_url=_rewrite_loopback_url(_required_env("RERANK_BASE_URL")),
        rerank_api_key=_required_env("RERANK_API_KEY"),
        rerank_model=_required_env("RERANK_MODEL"),
        rerank_timeout=_env_float("RERANK_TIMEOUT"),
        max_results=_env_int("RERANK_MAX_RESULTS"),
    )
    mcp = MCPConfig(
        host=_required_env("MCP_HOST"),
        port=_env_int("MCP_PORT"),
        transport=_required_env("MCP_TRANSPORT"),
        stateless=_env_bool("MCP_STATELESS"),
        json_response=_env_bool("MCP_JSON_RESPONSE"),
        max_request_body_size=_env_int("MCP_MAX_REQUEST_BODY_SIZE"),
    )
    return AppConfig(
        database=database,
        llm=llm,
        vector_store=vector_store,
        embedding=embedding,
        mcp=mcp,
        retrieval=retrieval,
    )


def get_config() -> AppConfig:
    """Return the process-wide configuration loaded from ``.env``."""
    global _config_instance
    if _config_instance is None:
        _config_instance = load_config()
    return _config_instance


_config_instance: Optional[AppConfig] = None
