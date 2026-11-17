import tempfile
import unittest
from unittest.mock import Mock, patch

import chromadb
from chromadb.config import Settings

from config import ConfigurationError, EmbeddingConfig
from embedding import (
    EMBEDDING_MODEL_METADATA_KEY,
    TeiEmbeddingFunction,
    discard_incompatible_training_collections,
    stamp_training_collections,
)


def _plain(vectors):
    return [[round(float(value), 6) for value in vector] for vector in vectors]


def _close_client(client) -> None:
    client.close()


def _embedding_config() -> EmbeddingConfig:
    return EmbeddingConfig(
        base_url="http://127.0.0.1:8001",
        model="BAAI/bge-large-zh-v1.5",
        query_instruction="为这个句子生成表示以用于检索相关文章：",
        timeout=3,
    )


class TeiEmbeddingFunctionTests(unittest.TestCase):
    @patch("embedding.requests.post")
    def test_query_receives_the_instruction_and_documents_do_not(self, post):
        response = Mock(status_code=200)
        response.json.side_effect = [
            [[0.1, 0.2]],
            [[0.3, 0.4]],
        ]
        post.return_value = response
        function = TeiEmbeddingFunction(_embedding_config())

        documents = function(["CREATE TABLE t (id INT)"])
        queries = function.embed_query(["有多少用户"])

        self.assertEqual(_plain(documents), [[0.1, 0.2]])
        self.assertEqual(_plain(queries), [[0.3, 0.4]])
        stored_body = post.call_args_list[0].kwargs["json"]
        query_body = post.call_args_list[1].kwargs["json"]
        self.assertEqual(stored_body["inputs"], ["CREATE TABLE t (id INT)"])
        self.assertEqual(
            query_body["inputs"],
            ["为这个句子生成表示以用于检索相关文章：有多少用户"],
        )
        self.assertTrue(stored_body["truncate"])
        self.assertEqual(post.call_args_list[0].args[0], "http://127.0.0.1:8001/embed")

    @patch("embedding.requests.post")
    def test_embedding_http_failure_raises(self, post):
        import requests

        post.side_effect = requests.ConnectionError("down")
        function = TeiEmbeddingFunction(_embedding_config())

        with self.assertRaises(RuntimeError):
            function(["ddl"])


class TrainingStoreTests(unittest.TestCase):
    def test_empty_unmarked_collection_is_discarded(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
            client = chromadb.PersistentClient(
                path=path, settings=Settings(anonymized_telemetry=False)
            )
            try:
                client.get_or_create_collection("sql")
                discard_incompatible_training_collections(
                    path, "BAAI/bge-large-zh-v1.5"
                )
                names = [collection.name for collection in client.list_collections()]
            finally:
                _close_client(client)

        self.assertNotIn("sql", names)

    def test_nonempty_unmarked_collection_stops_startup(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
            client = chromadb.PersistentClient(
                path=path, settings=Settings(anonymized_telemetry=False)
            )
            try:
                collection = client.get_or_create_collection("ddl")
                collection.add(
                    ids=["1"],
                    documents=["CREATE TABLE t (id INT)"],
                    embeddings=[[0.1, 0.2]],
                )

                with self.assertRaises(ConfigurationError):
                    discard_incompatible_training_collections(
                        path, "BAAI/bge-large-zh-v1.5"
                    )
            finally:
                _close_client(client)

    def test_stamp_records_the_embedding_model(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
            client = chromadb.PersistentClient(
                path=path, settings=Settings(anonymized_telemetry=False)
            )
            try:
                client.get_or_create_collection("sql")
                client.get_or_create_collection("ddl")
                client.get_or_create_collection("documentation")
                vanna = Mock(
                    sql_collection=client.get_collection("sql"),
                    ddl_collection=client.get_collection("ddl"),
                    documentation_collection=client.get_collection("documentation"),
                )

                stamp_training_collections(vanna, "BAAI/bge-large-zh-v1.5")

                self.assertEqual(
                    client.get_collection("sql").metadata[EMBEDDING_MODEL_METADATA_KEY],
                    "BAAI/bge-large-zh-v1.5",
                )
                discard_incompatible_training_collections(
                    path, "BAAI/bge-large-zh-v1.5"
                )
                names = [collection.name for collection in client.list_collections()]
            finally:
                _close_client(client)

        self.assertIn("sql", names)
