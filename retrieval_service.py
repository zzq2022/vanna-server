"""Internal retrieval and SQL prompt orchestration for the MCP server."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import requests
from config import (
    DEFAULT_RERANK_BASE_URL,
    DEFAULT_RERANK_MODEL,
    DEFAULT_RERANK_TIMEOUT_SECONDS,
    DEFAULT_RETRIEVAL_MAX_RESULTS,
)

logger = logging.getLogger(__name__)

DEFAULT_RETRIEVAL_WORKERS = 3


class RetrievalService:
    """三路向量召回和可选二阶段 Rerank 服务。"""

    def __init__(self, vanna_instance: Any, config: Optional[Dict[str, Any]] = None):
        self.vn = vanna_instance
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.rerank_url = str(
            self.config.get(
                "rerank_base_url",
                os.getenv("RERANK_BASE_URL", DEFAULT_RERANK_BASE_URL),
            )
        ).rstrip("/")
        self.rerank_api_key = self.config.get(
            "rerank_api_key", os.getenv("RERANK_API_KEY", "")
        )
        self.rerank_model = self.config.get(
            "rerank_model", os.getenv("RERANK_MODEL", DEFAULT_RERANK_MODEL)
        )
        self.rerank_enabled = bool(self.config.get("rerank_enabled", False))
        self.rerank_timeout = float(
            self.config.get(
                "rerank_timeout",
                os.getenv("RERANK_TIMEOUT", DEFAULT_RERANK_TIMEOUT_SECONDS),
            )
        )
        self.max_results = int(
            self.config.get(
                "max_results",
                os.getenv("RERANK_MAX_RESULTS", DEFAULT_RETRIEVAL_MAX_RESULTS),
            )
        )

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

        if use_rerank and self.rerank_enabled and self.rerank_api_key:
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
            results: Dict[str, List[Any]] = {}
            for name, future in futures.items():
                try:
                    results[name] = future.result() or []
                except Exception as exc:
                    logger.warning("Retrieval source '%s' failed: %s", name, exc)
                    results[name] = []
        return results["ddl"], results["doc"], results["sql"]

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

        results = self._request_rerank(question, documents, top_k)
        if not results:
            raise ValueError("Rerank response contains no ranked documents")
        reranked_ddl: List[str] = []
        reranked_docs: List[str] = []
        scores: List[float] = []
        for item in results:
            index = item.get("index")
            if not isinstance(index, int) or index < 0 or index >= len(documents):
                raise ValueError("Rerank response contains an invalid document index")
            score = item.get("relevance_score")
            if isinstance(score, (int, float)):
                scores.append(round(float(score), 4))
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
        self, question: str, documents: Sequence[Dict[str, str]], top_k: int
    ) -> List[Dict[str, Any]]:
        headers = {
            "Authorization": f"Bearer {self.rerank_api_key}",
            "Content-Type": "application/json",
        }
        endpoint = (
            self.rerank_url
            if self.rerank_url.endswith("/rerank")
            else f"{self.rerank_url}/rerank"
        )
        response = requests.post(
            endpoint,
            json={
                "model": self.rerank_model,
                "query": question,
                "documents": [item["content"] for item in documents],
                "top_n": top_k or len(documents),
            },
            headers=headers,
            timeout=self.rerank_timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Rerank request failed with HTTP {response.status_code}")
        payload = response.json()
        results = payload.get("results")
        if not isinstance(results, list):
            raise ValueError("Rerank response does not contain a results list")
        return results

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
        llm_response = self.vn.submit_prompt(prompt, **kwargs)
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
                llm_response = self.vn.submit_prompt(prompt, **kwargs)
            except Exception as exc:
                return f"Error running intermediate SQL: {exc}"

        return self.vn.extract_sql(llm_response)
