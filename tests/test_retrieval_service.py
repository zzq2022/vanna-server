import os
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from config import (
    AppConfig,
    DOCKER_LOOPBACK_ALIAS_ENV,
    DatabaseConfig,
    EmbeddingConfig,
    LLMConfig,
    MCPConfig,
    RetrievalConfig,
    VectorStoreConfig,
    load_config,
)
import vanna_instance
from retrieval_service import RetrievalService, strip_model_thinking
from vanna_instance import MultiDbVanna
from vanna.legacy.base import VannaBase


class FakeVanna:
    def get_related_ddl(self, question):
        return ["ddl-1"]

    def get_related_documentation(self, question):
        raise RuntimeError("documentation unavailable")

    def get_similar_question_sql(self, question):
        return [{"question": "q", "sql": "SELECT 1"}]


class FakeVannaWithDocs(FakeVanna):
    def get_related_documentation(self, question):
        return ["doc-1"]


class _FailingVanna:
    def get_related_ddl(self, question, **kwargs):
        raise RuntimeError("embedding down")

    def get_related_documentation(self, question, **kwargs):
        raise RuntimeError("embedding down")

    def get_similar_question_sql(self, question, **kwargs):
        raise RuntimeError("embedding down")


class FakeVannaWithRetrievalKwargs(FakeVannaWithDocs):
    def __init__(self):
        self.received_kwargs = []

    def get_related_ddl(self, question, **kwargs):
        self.received_kwargs.append(kwargs)
        return super().get_related_ddl(question)

    def get_related_documentation(self, question, **kwargs):
        self.received_kwargs.append(kwargs)
        return super().get_related_documentation(question)

    def get_similar_question_sql(self, question, **kwargs):
        self.received_kwargs.append(kwargs)
        return super().get_similar_question_sql(question)


def retrieval_config(**overrides):
    config = {
        "enabled": True,
        "rerank_enabled": False,
        "rerank_base_url": "http://rerank.test/v1/rerank",
        "rerank_api_key": "",
        "rerank_timeout": 3,
        "max_results": 2,
    }
    config.update(overrides)
    return config


class RetrievalServiceTests(unittest.TestCase):
    def test_retrieve_keeps_other_sources_when_one_source_fails(self):
        service = RetrievalService(FakeVanna(), retrieval_config())

        result = service.retrieve("问题")

        self.assertEqual(result["ddl_list"], ["ddl-1"])
        self.assertEqual(result["doc_list"], [])
        self.assertEqual(result["question_sql_list"][0]["sql"], "SELECT 1")
        self.assertFalse(result["stats"]["reranked"])

    def test_rerank_reorders_only_ddl_and_docs(self):
        service = RetrievalService(
            FakeVannaWithDocs(),
            retrieval_config(
                rerank_enabled=True,
                rerank_api_key="test-key",
            ),
        )
        service._request_rerank = Mock(
            return_value=[
                {"index": 1, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.8},
            ]
        )

        result = service.retrieve("问题")

        self.assertEqual(result["ddl_list"], ["ddl-1"])
        self.assertEqual(result["doc_list"], ["doc-1"])
        self.assertEqual(result["question_sql_list"][0]["sql"], "SELECT 1")
        self.assertTrue(result["stats"]["reranked"])

    def test_rerank_failure_returns_original_context(self):
        service = RetrievalService(
            FakeVannaWithDocs(),
            retrieval_config(rerank_enabled=True, rerank_api_key="test-key"),
        )
        service._request_rerank = Mock(side_effect=RuntimeError("timeout"))

        result = service.retrieve("问题")

        self.assertEqual(result["ddl_list"], ["ddl-1"])
        self.assertEqual(result["doc_list"], ["doc-1"])
        self.assertFalse(result["stats"]["reranked"])

    def test_empty_rerank_response_returns_original_context(self):
        service = RetrievalService(
            FakeVannaWithDocs(),
            retrieval_config(rerank_enabled=True, rerank_api_key="test-key"),
        )
        service._request_rerank = Mock(return_value=[])

        result = service.retrieve("问题")

        self.assertEqual(result["ddl_list"], ["ddl-1"])
        self.assertEqual(result["doc_list"], ["doc-1"])
        self.assertFalse(result["stats"]["reranked"])

    @patch("retrieval_service.requests.post")
    def test_rerank_uses_tei_without_api_key(self, post):
        response = Mock(status_code=200)
        response.json.return_value = [
            {"index": 1, "score": 0.91},
            {"index": 0, "score": 0.2},
        ]
        post.return_value = response
        service = RetrievalService(
            FakeVannaWithDocs(),
            retrieval_config(
                rerank_enabled=True,
                rerank_api_key="",
                rerank_base_url="http://127.0.0.1:8002",
            ),
        )

        result = service.retrieve("问题")

        body = post.call_args.kwargs["json"]
        headers = post.call_args.kwargs["headers"]
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8002/rerank")
        self.assertEqual(body["query"], "问题")
        self.assertEqual(body["texts"], ["ddl-1", "doc-1"])
        self.assertNotIn("documents", body)
        self.assertNotIn("Authorization", headers)
        self.assertEqual(result["ddl_list"], ["ddl-1"])
        self.assertEqual(result["doc_list"], ["doc-1"])
        self.assertTrue(result["stats"]["reranked"])

    def test_embedding_retrieval_failure_stops_the_question(self):
        service = RetrievalService(_FailingVanna(), retrieval_config())

        with self.assertRaises(RuntimeError):
            service.retrieve("问题")

    def test_generate_sql_uses_reranked_context(self):
        vn = Mock()
        vn.get_sql_prompt.return_value = [{"role": "user", "content": "prompt"}]
        vn.submit_prompt.return_value = "SELECT 1;"
        vn.extract_sql.side_effect = lambda value: value
        service = RetrievalService(
            vn,
            retrieval_config(),
        )
        service.retrieve = Mock(
            return_value={
                "question_sql_list": [{"question": "示例", "sql": "SELECT 1"}],
                "ddl_list": ["CREATE TABLE t (id INT);"],
                "doc_list": ["t 表"],
                "stats": {"reranked": False},
            }
        )

        sql = service.generate_sql("查询 t")

        self.assertEqual(sql, "SELECT 1;")
        vn.get_sql_prompt.assert_called_once()
        vn.submit_prompt.assert_called_once_with(vn.get_sql_prompt.return_value)

    def test_generate_sql_passes_kwargs_to_retrieval_sources(self):
        vn = FakeVannaWithRetrievalKwargs()
        service = RetrievalService(vn, retrieval_config())
        service.vn.get_sql_prompt = Mock(return_value=[])
        service.vn.submit_prompt = Mock(return_value="SELECT 1")
        service.vn.extract_sql = Mock(return_value="SELECT 1")

        result = service.generate_sql("查询", n_results=4)

        self.assertEqual(result, "SELECT 1")
        self.assertEqual(vn.received_kwargs, [{"n_results": 4}] * 3)

    def test_generate_sql_denies_intermediate_sql_without_data_access(self):
        vn = Mock()
        vn.get_sql_prompt.return_value = [{"role": "user", "content": "prompt"}]
        vn.submit_prompt.return_value = "intermediate_sql SELECT value FROM t"
        vn.extract_sql.side_effect = lambda value: value
        service = RetrievalService(vn, retrieval_config())
        service.retrieve = Mock(
            return_value={
                "question_sql_list": [],
                "ddl_list": [],
                "doc_list": [],
                "stats": {"reranked": False},
            }
        )

        result = service.generate_sql("查询 t", allow_llm_to_see_data=False)

        self.assertIn("not allowed to see the data", result)
        vn.run_sql.assert_not_called()

    def test_generate_sql_returns_intermediate_sql_error(self):
        vn = Mock()
        vn.get_sql_prompt.return_value = [{"role": "user", "content": "prompt"}]
        vn.submit_prompt.return_value = "intermediate_sql SELECT value FROM t"
        vn.extract_sql.side_effect = lambda value: value
        vn.run_sql.side_effect = RuntimeError("database unavailable")
        service = RetrievalService(vn, {"rerank_enabled": False})
        service.retrieve = Mock(
            return_value={
                "question_sql_list": [],
                "ddl_list": [],
                "doc_list": [],
                "stats": {"reranked": False},
            }
        )

        result = service.generate_sql("查询 t", allow_llm_to_see_data=True)

        self.assertEqual(result, "Error running intermediate SQL: database unavailable")


class ModelThinkingTests(unittest.TestCase):
    def test_strip_model_thinking_keeps_the_sql_after_the_close_tag(self):
        response = (
            "select customer_no from the comment.\n"
            "</think>\n"
            "SELECT customer_name FROM customers WHERE city = '杭州';"
        )
        self.assertEqual(
            strip_model_thinking(response),
            "SELECT customer_name FROM customers WHERE city = '杭州';",
        )


class RetrievalIntegrationTests(unittest.TestCase):
    def test_load_config_requires_runtime_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as context:
                load_config()

        self.assertIn("DB_TYPE", str(context.exception))

    def test_load_config_reads_complete_runtime_environment(self):
        runtime_env = {
            "DB_TYPE": "sqlite",
            "DB_HOST": "",
            "DB_PORT": "0",
            "DB_NAME": ":memory:",
            "DB_USER": "",
            "DB_PASSWORD": "",
            "LLM_MODEL": "test-model",
            "OPENAI_API_KEY": "test-key",
            "LLM_BASE_URL": "",
            "LLM_TEMPERATURE": "0.2",
            "CHROMA_HOST": "chroma.test",
            "CHROMA_PORT": "9200",
            "EMBEDDING_BASE_URL": "http://127.0.0.1:8001",
            "EMBEDDING_MODEL": "BAAI/bge-large-zh-v1.5",
            "EMBEDDING_QUERY_INSTRUCTION": "为这个句子生成表示以用于检索相关文章：",
            "EMBEDDING_TIMEOUT": "15",
            "RETRIEVAL_ENABLED": "true",
            "RERANK_ENABLED": "false",
            "RERANK_BASE_URL": "http://rerank.test/v1/rerank",
            "RERANK_API_KEY": "",
            "RERANK_TIMEOUT": "3",
            "RERANK_MAX_RESULTS": "2",
            "MCP_HOST": "127.0.0.1",
            "MCP_PORT": "9100",
            "MCP_STATELESS": "true",
            "MCP_JSON_RESPONSE": "true",
            "MCP_MAX_REQUEST_BODY_SIZE": "1024",
            "MCP_WORKERS": "2",
        }
        with patch.dict(os.environ, runtime_env, clear=True):
            config = load_config()

        self.assertEqual(config.database.name, ":memory:")
        self.assertEqual(config.llm.temperature, 0.2)
        self.assertEqual(config.vector_store, VectorStoreConfig(host="chroma.test", port=9200))
        self.assertEqual(config.embedding.base_url, "http://127.0.0.1:8001")
        self.assertEqual(config.embedding.model, "BAAI/bge-large-zh-v1.5")
        self.assertEqual(config.retrieval.rerank_timeout, 3.0)
        self.assertEqual(config.mcp.port, 9100)
        self.assertEqual(config.mcp.workers, 2)

    def test_load_config_rewrites_loopback_database_and_model_urls(self):
        runtime_env = {
            "DB_TYPE": "sqlite",
            "DB_HOST": "127.0.0.1",
            "DB_PORT": "0",
            "DB_NAME": ":memory:",
            "DB_USER": "",
            "DB_PASSWORD": "",
            "LLM_MODEL": "test-model",
            "OPENAI_API_KEY": "test-key",
            "LLM_BASE_URL": "http://127.0.0.1:9000/v1",
            "LLM_TEMPERATURE": "0.2",
            "CHROMA_HOST": "chroma.test",
            "CHROMA_PORT": "9200",
            "EMBEDDING_BASE_URL": "http://127.0.0.1:8001",
            "EMBEDDING_MODEL": "BAAI/bge-large-zh-v1.5",
            "EMBEDDING_QUERY_INSTRUCTION": "instr",
            "EMBEDDING_TIMEOUT": "15",
            "RETRIEVAL_ENABLED": "true",
            "RERANK_ENABLED": "true",
            "RERANK_BASE_URL": "http://localhost:8002",
            "RERANK_API_KEY": "",
            "RERANK_TIMEOUT": "3",
            "RERANK_MAX_RESULTS": "2",
            "MCP_HOST": "127.0.0.1",
            "MCP_PORT": "9100",
            "MCP_STATELESS": "true",
            "MCP_JSON_RESPONSE": "true",
            "MCP_MAX_REQUEST_BODY_SIZE": "1024",
            "MCP_WORKERS": "1",
            DOCKER_LOOPBACK_ALIAS_ENV: "host.docker.internal",
        }
        with patch.dict(os.environ, runtime_env, clear=True):
            config = load_config()

        self.assertEqual(config.embedding.base_url, "http://host.docker.internal:8001")
        self.assertEqual(config.retrieval.rerank_base_url, "http://host.docker.internal:8002")
        self.assertEqual(config.llm.base_url, "http://127.0.0.1:9000/v1")
        self.assertEqual(config.database.host, "host.docker.internal")
        self.assertEqual(config.llm.timeout, 120.0)

    def test_vanna_delegates_generate_sql_to_retrieval_service(self):
        vn = MultiDbVanna.__new__(MultiDbVanna)
        vn.retrieval_service = Mock(generate_sql=Mock(return_value="SELECT 1"))

        result = vn.generate_sql("查询")

        self.assertEqual(result, "SELECT 1")
        vn.retrieval_service.generate_sql.assert_called_once_with(
            "查询", allow_llm_to_see_data=False
        )

    def test_ask_passes_allow_llm_to_see_data_to_generate_sql(self):
        vn = MultiDbVanna.__new__(MultiDbVanna)
        vn.retrieval_service = Mock()
        vn.retrieval_service.enabled = True
        vn.retrieval_service.generate_sql.return_value = "SELECT 1"
        vn.run_sql_is_set = True
        vn.run_sql = Mock(return_value=pd.DataFrame({"value": [1]}))

        result = VannaBase.ask(
            vn,
            question="问题",
            print_results=False,
            auto_train=False,
            visualize=False,
            allow_llm_to_see_data=True,
        )

        self.assertEqual(result[0], "SELECT 1")
        vn.retrieval_service.generate_sql.assert_called_once_with(
            "问题", allow_llm_to_see_data=True
        )

    def test_create_vanna_attaches_retrieval_service_after_sql_adapter(self):
        config = AppConfig(
            database=DatabaseConfig(
                type="sqlite",
                host="",
                port=0,
                name=":memory:",
                user="",
                password="",
            ),
            llm=LLMConfig(
                model="test-model",
                api_key="test-key",
                base_url="",
                temperature=0.2,
                timeout=120,
            ),
            vector_store=VectorStoreConfig(host="chroma.test", port=9200),
            embedding=EmbeddingConfig(
                base_url="http://127.0.0.1:8001",
                model="BAAI/bge-large-zh-v1.5",
                query_instruction="instr",
                timeout=15,
            ),
            mcp=MCPConfig(
                host="127.0.0.1",
                port=9100,
                stateless=True,
                json_response=True,
                max_request_body_size=1024,
                workers=1,
            ),
            retrieval=RetrievalConfig(
                enabled=True,
                rerank_enabled=False,
                rerank_base_url="http://rerank.test/v1/rerank",
                rerank_api_key="",
                rerank_timeout=3,
                max_results=2,
            ),
        )
        fake_vn = Mock()
        fake_adapter = Mock(run_sql_func=Mock(), dialect="SQLite")

        fake_client = Mock(list_collections=Mock(return_value=[]))
        with patch.object(
            vanna_instance.chromadb, "HttpClient", return_value=fake_client
        ) as connect, patch.object(
            vanna_instance, "MultiDbVanna", return_value=fake_vn
        ) as construct, patch.object(
            vanna_instance.DatabaseAdapterFactory, "create", return_value=fake_adapter
        ):
            result = vanna_instance.create_vanna(config)

        self.assertIs(result, fake_vn)
        self.assertEqual(connect.call_args.kwargs["host"], config.vector_store.host)
        self.assertEqual(connect.call_args.kwargs["port"], config.vector_store.port)
        self.assertIs(construct.call_args.kwargs["config"]["client"], fake_client)
        self.assertIsNotNone(result.retrieval_service)
        self.assertTrue(result.retrieval_service.enabled)
        self.assertIs(result.run_sql, fake_adapter.run_sql_func)

if __name__ == "__main__":
    unittest.main()
