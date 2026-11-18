"""Internal retrieval and SQL prompt orchestration for the MCP server."""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Union

import requests
from config import DEFAULT_RERANK_TIMEOUT, DEFAULT_RETRIEVAL_MAX_RESULTS, RetrievalConfig

logger = logging.getLogger(__name__)

DEFAULT_RETRIEVAL_WORKERS = 3
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
_THINK_UNCLOSED = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def strip_model_thinking(text: str) -> str:
    """去掉模型回答里的推理段，只留下给 SQL 与问数正文（支持已闭合和未闭合截断的 think 块）。"""
    if not text:
        return text
    cleaned = _THINK_BLOCK.sub("", text)
    cleaned = _THINK_CLOSE.split(cleaned)[-1].strip()
    return _THINK_UNCLOSED.sub("", cleaned).strip()


class RetrievalService:
    """三路向量召回和可选二阶段 Rerank 服务。"""

    def __init__(
        self,
        vanna_instance: Any,
        config: Optional[Union[RetrievalConfig, Dict[str, Any]]] = None,
    ):
        self.vn = vanna_instance
        if isinstance(config, RetrievalConfig):
            cfg = config.to_dict()
        elif isinstance(config, dict):
            cfg = config
        else:
            cfg = {}

        self.config = cfg
        self.enabled = bool(cfg.get("enabled", True))
        self.rerank_url = str(cfg.get("rerank_base_url", "")).rstrip("/")
        self.rerank_api_key = str(cfg.get("rerank_api_key", ""))
        self.rerank_enabled = bool(cfg.get("rerank_enabled", False))
        self.rerank_timeout = float(cfg.get("rerank_timeout", DEFAULT_RERANK_TIMEOUT))
        self.max_results = int(cfg.get("max_results", DEFAULT_RETRIEVAL_MAX_RESULTS))

    def retrieve(
        self, question: str, options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """并发召回 DDL、文档和 Q-SQL，并按配置执行 Rerank。"""
        options = dict(options or {})
        retrieval_kwargs = options.pop("retrieval_kwargs", {})
        if not isinstance(retrieval_kwargs, dict):
            retrieval_kwargs = {}
        started_at = time.monotonic()
        max_results = int(options.get("max_results", self.max_results))
        use_rerank = bool(options.get("use_rerank", self.rerank_enabled))

        ddl_list, doc_list, question_sql_list = self._retrieve_sources(
            question, **retrieval_kwargs
        )
        stats: Dict[str, Any] = {
            "retrieval_time": round(time.monotonic() - started_at, 3),
            "initial_counts": {
                "ddl": len(ddl_list),
                "doc": len(doc_list),
                "sql": len(question_sql_list),
            },
            "reranked": False,
        }

        if use_rerank and self.rerank_enabled and self.rerank_url:
            rerank_started_at = time.monotonic()
            try:
                ddl_list, doc_list, rerank_stats = self._rerank_documents(
                    question, ddl_list, doc_list, max_results
                )
                stats.update(rerank_stats)
            except Exception as exc:  # fail open to the original vector recall
                logger.warning("Rerank failed; using original retrieval context: %s", exc)
                stats["reranked"] = False
            stats["rerank_time"] = round(
                time.monotonic() - rerank_started_at, 3
            )

        stats["total_time"] = round(time.monotonic() - started_at, 3)
        return {
            "question_sql_list": question_sql_list,
            "ddl_list": ddl_list,
            "doc_list": doc_list,
            "stats": stats,
        }

    def _retrieve_sources(
        self, question: str, **kwargs: Any
    ) -> tuple[List[Any], List[Any], List[Any]]:
        """并发执行三路召回；单路失败只影响该路结果。"""
        retrieval_methods = {
            "ddl": self.vn.get_related_ddl,
            "doc": self.vn.get_related_documentation,
            "sql": self.vn.get_similar_question_sql,
        }
        with ThreadPoolExecutor(max_workers=DEFAULT_RETRIEVAL_WORKERS) as executor:
            futures = {
                name: executor.submit(method, question, **kwargs)
                for name, method in retrieval_methods.items()
            }
            results: Dict[str, Optional[List[Any]]] = {}
            for name, future in futures.items():
                try:
                    results[name] = future.result() or []
                except Exception as exc:
                    logger.warning("Retrieval source '%s' failed: %s", name, exc)
                    results[name] = None
        if all(value is None for value in results.values()):
            raise RuntimeError(
                "Embedding retrieval failed for ddl, documentation, and question-SQL"
            )
        return (
            results["ddl"] or [],
            results["doc"] or [],
            results["sql"] or [],
        )

    def _rerank_documents(
        self,
        question: str,
        ddl_list: Sequence[str],
        doc_list: Sequence[str],
        top_k: int,
    ) -> tuple[List[str], List[str], Dict[str, Any]]:
        documents = [
            {"type": "ddl", "content": content} for content in ddl_list
        ] + [
            {"type": "doc", "content": content} for content in doc_list
        ]
        if not documents:
            return list(ddl_list), list(doc_list), {"reranked": False}

        results = self._ranked_results(
            self._request_rerank(question, documents),
            len(documents),
            top_k,
        )
        if not results:
            raise ValueError("Rerank response contains no ranked documents")
        reranked_ddl: List[str] = []
        reranked_docs: List[str] = []
        scores: List[float] = []
        for item in results:
            index = item.get("index")
            if not isinstance(index, int) or index < 0 or index >= len(documents):
                raise ValueError("Rerank response contains an invalid document index")
            score = _result_score(item)
            if score is not None:
                scores.append(round(score, 4))
            document = documents[index]
            if document["type"] == "ddl":
                reranked_ddl.append(document["content"])
            else:
                reranked_docs.append(document["content"])

        if not reranked_ddl:
            reranked_ddl = list(ddl_list[:1])
        if not reranked_docs:
            reranked_docs = list(doc_list[:1])
        return reranked_ddl, reranked_docs, {
            "reranked": True,
            "top_relevance_scores": scores[:3],
        }

    def _request_rerank(
        self, question: str, documents: Sequence[Dict[str, str]]
    ) -> List[Dict[str, Any]]:
        headers = {"Content-Type": "application/json"}
        if self.rerank_api_key:
            headers["Authorization"] = f"Bearer {self.rerank_api_key}"
        endpoint = (
            self.rerank_url
            if self.rerank_url.endswith("/rerank")
            else f"{self.rerank_url}/rerank"
        )
        try:
            response = requests.post(
                endpoint,
                json={
                    "query": question,
                    "texts": [item["content"] for item in documents],
                    "truncate": True,
                },
                headers=headers,
                timeout=self.rerank_timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError("Rerank request failed") from exc
        if response.status_code != 200:
            raise RuntimeError(f"Rerank request failed with HTTP {response.status_code}")
        return _rerank_results(response.json())

    def _ranked_results(
        self,
        results: Sequence[Dict[str, Any]],
        document_count: int,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        for item in results:
            index = item.get("index")
            if not isinstance(index, int) or index < 0 or index >= document_count:
                raise ValueError("Rerank response contains an invalid document index")
        ranked = sorted(
            results,
            key=lambda item: (
                _result_score(item)
                if _result_score(item) is not None
                else float("-inf")
            ),
            reverse=True,
        )
        limit = top_k or document_count
        return list(ranked[:limit])

    def generate_sql(
        self,
        question: str,
        allow_llm_to_see_data: bool = False,
        **kwargs: Any,
    ) -> str:
        """使用精排后的上下文生成 SQL，并兼容 Vanna 中间查询。"""
        if kwargs:
            context = self.retrieve(
                question,
                options={"retrieval_kwargs": kwargs},
            )
        else:
            context = self.retrieve(question)
        initial_prompt = None
        vn_config = getattr(self.vn, "config", None)
        if isinstance(vn_config, dict):
            initial_prompt = vn_config.get("initial_prompt")

        prompt = self.vn.get_sql_prompt(
            initial_prompt=initial_prompt,
            question=question,
            question_sql_list=context["question_sql_list"],
            ddl_list=context["ddl_list"],
            doc_list=context["doc_list"],
            **kwargs,
        )
        llm_response = strip_model_thinking(self.vn.submit_prompt(prompt, **kwargs))
        if "intermediate_sql" in (llm_response or ""):
            if not allow_llm_to_see_data:
                return (
                    "The LLM is not allowed to see the data in your database. "
                    "Your question requires database introspection to generate the necessary SQL. "
                    "Please set allow_llm_to_see_data=True to enable this."
                )

            intermediate_sql = self.vn.extract_sql(llm_response)
            try:
                df = self.vn.run_sql(intermediate_sql)
                prompt = self.vn.get_sql_prompt(
                    initial_prompt=initial_prompt,
                    question=question,
                    question_sql_list=context["question_sql_list"],
                    ddl_list=context["ddl_list"],
                    doc_list=context["doc_list"]
                    + [
                        "The following is a pandas DataFrame with the results of the "
                        f"intermediate SQL query {intermediate_sql}: \n{df.to_markdown()}"
                    ],
                    **kwargs,
                )
                llm_response = strip_model_thinking(self.vn.submit_prompt(prompt, **kwargs))
            except Exception as exc:
                return f"Error running intermediate SQL: {exc}"

        return self.vn.extract_sql(llm_response)


def _rerank_results(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        results = payload
    elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
        results = payload["results"]
    else:
        raise ValueError("Rerank response does not contain a results list")
    if not all(isinstance(item, dict) for item in results):
        raise ValueError("Rerank response contains an invalid document index")
    return results


def _result_score(item: Dict[str, Any]) -> Optional[float]:
    value = item.get("relevance_score", item.get("score"))
    if isinstance(value, (int, float)):
        return float(value)
    return None
