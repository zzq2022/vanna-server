"""TEI Embedding client and training-store compatibility checks."""

from __future__ import annotations

import logging
from typing import Any, Sequence
from urllib.parse import urljoin

import chromadb
import requests
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings

from config import ConfigurationError, EmbeddingConfig

logger = logging.getLogger(__name__)

TRAINING_COLLECTIONS: tuple[str, ...] = ("sql", "ddl", "documentation")
EMBEDDING_MODEL_METADATA_KEY: str = "embedding_model"


class TeiEmbeddingFunction(EmbeddingFunction[Documents]):
    """Call a TEI ``/embed`` endpoint.

    Stored training text is embedded as written. ``embed_query`` adds the
    retrieval instruction before calling the same endpoint.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._endpoint = _service_endpoint(config.base_url, "embed")

    @staticmethod
    def name() -> str:
        # Chroma skips its embedding-function conflict check when the name is
        # "default". Collections created before this client used that name.
        # The model that owns the vectors is stored as collection metadata.
        return "default"

    def get_config(self) -> dict[str, Any]:
        return NotImplemented

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> Any:
        return NotImplemented

    def __call__(self, input: Documents) -> Embeddings:
        return self._embed(list(input))

    def embed_query(self, input: Documents) -> Embeddings:
        return self(self._instructed_queries(input))

    def _instructed_queries(self, texts: Documents) -> list[str]:
        instruction = self._config.query_instruction
        if not instruction:
            return list(texts)
        instructed: list[str] = []
        for text in texts:
            if text.startswith(instruction):
                instructed.append(text)
            else:
                instructed.append(f"{instruction}{text}")
        return instructed

    def _embed(self, texts: Sequence[str]) -> Embeddings:
        try:
            response = requests.post(
                self._endpoint,
                json={"inputs": list(texts), "truncate": True},
                timeout=self._config.timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError("Embedding service request failed") from exc
        if response.status_code != 200:
            raise RuntimeError(
                f"Embedding service failed with HTTP {response.status_code}"
            )
        return _parse_embeddings(response.json(), len(texts))


def discard_incompatible_training_collections(path: str, model: str) -> None:
    """Drop empty collections from another Embedding model.

    A non-empty collection recorded under a different model, or with no model
    marker, stops startup. Those vectors cannot be queried by the current model.
    """
    client = chromadb.PersistentClient(
        path=path, settings=Settings(anonymized_telemetry=False)
    )
    try:
        _discard_incompatible_collections(client, model)
    finally:
        client.close()


def _discard_incompatible_collections(client: Any, model: str) -> None:
    for collection in client.list_collections():
        name = _collection_name(collection)
        if name not in TRAINING_COLLECTIONS:
            continue
        recorded = _recorded_model(collection)
        if recorded == model:
            continue
        if _collection_count(collection) == 0:
            logger.info(
                "Discarding empty training collection %s recorded for %s",
                name,
                recorded or "an unknown embedding model",
            )
            client.delete_collection(name)
            continue
        raise ConfigurationError(
            f"Training collection {name} belongs to embedding model "
            f"{recorded or 'unknown'} and already contains vectors. "
            f"Discard that store before using {model}."
        )


def stamp_training_collections(vanna_instance: Any, model: str) -> None:
    """Record the Embedding model on the three training collections."""
    metadata = {EMBEDDING_MODEL_METADATA_KEY: model}
    for name in TRAINING_COLLECTIONS:
        collection = _vanna_collection(vanna_instance, name)
        collection.modify(metadata=metadata)


def _service_endpoint(base_url: str, route: str) -> str:
    normalized = base_url.rstrip("/") + "/"
    if normalized.rstrip("/").endswith(f"/{route}"):
        return normalized.rstrip("/")
    return urljoin(normalized, route)


def _parse_embeddings(payload: Any, expected: int) -> Embeddings:
    if not isinstance(payload, list) or not payload:
        raise RuntimeError("Embedding response does not contain vectors")
    if isinstance(payload[0], (int, float)):
        vectors: list[Any] = [payload]
    else:
        vectors = payload
    if len(vectors) != expected:
        raise RuntimeError("Embedding response count does not match the input")
    return vectors


def _collection_name(collection: Any) -> str:
    name = getattr(collection, "name", None)
    if isinstance(name, str):
        return name
    if isinstance(collection, str):
        return collection
    raise RuntimeError("Chroma collection listing did not include a name")


def _recorded_model(collection: Any) -> str:
    metadata = getattr(collection, "metadata", None) or {}
    recorded = metadata.get(EMBEDDING_MODEL_METADATA_KEY, "")
    return str(recorded) if recorded else ""


def _collection_count(collection: Any) -> int:
    if hasattr(collection, "count"):
        return int(collection.count())
    return 0


def _vanna_collection(vanna_instance: Any, name: str) -> Any:
    attribute = {
        "sql": "sql_collection",
        "ddl": "ddl_collection",
        "documentation": "documentation_collection",
    }[name]
    return getattr(vanna_instance, attribute)
