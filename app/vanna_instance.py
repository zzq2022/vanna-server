"""
Vanna 实例初始化模块 — 多数据库后端动态注入。

继承 Vanna Legacy 架构的 ChromaDB_VectorStore + OpenAI_Chat，
通过 DatabaseAdapterFactory 动态注入 ``run_sql`` 函数到 Vanna 实例。

MCP、Web 和训练脚本通过 HTTP 连接同一个 Chroma 服务。

接口契约:
    from vanna_instance import create_vanna
    vn = create_vanna()  # 返回配置好的 VannaBase 实例，已注入 run_sql

使用示例:
    vn = create_vanna()
    # 训练
    vn.train(ddl="CREATE TABLE users (id INT, name VARCHAR(100))")
    vn.train(question="查询所有用户", sql="SELECT * FROM users")
    # 问数
    sql = vn.generate_sql(question="有多少活跃用户？")
    df = vn.run_sql(sql)
"""

from __future__ import annotations

import logging
from typing import Optional

import chromadb
from chromadb.config import Settings
from vanna.legacy.base import VannaBase
from vanna.legacy.chromadb import ChromaDB_VectorStore
from vanna.legacy.openai import OpenAI_Chat

from config import AppConfig, get_config
from database_adapter import DatabaseAdapter, DatabaseAdapterFactory
from embedding import (
    EMBEDDING_MODEL_METADATA_KEY,
    TeiEmbeddingFunction,
    discard_incompatible_training_collections,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Vanna 实例类 — Legacy 架构混合封装
# ---------------------------------------------------------------------------

class MultiDbVanna(ChromaDB_VectorStore, OpenAI_Chat):
    """支持多数据库后端的 Vanna 实例。

    继承 Legacy 架构的 ChromaDB_VectorStore（向量存储 / RAG 检索）
    和 OpenAI_Chat（LLM 对话），通过多继承 Mixin 模式组合完整功能。

    ``run_sql`` 函数由 ``DatabaseAdapterFactory`` 动态注入，
    无需在此类中实现具体的数据库连接逻辑。

    Attributes:
        dialect: SQL 方言标识，由注入的适配器决定（如 "PostgreSQL", "DM"）。
        run_sql: SQL 执行函数，由适配器注入。
        run_sql_is_set: 标记 run_sql 是否已注入。
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        """初始化 Vanna 实例。

        分别调用两个父类的初始化方法，确保 ChromaDB 向量存储
        和 OpenAI LLM 客户端都正确初始化。

        当 ``config["base_url"]`` 非空时，预构建带自定义 base_url 的
        ``OpenAI`` 客户端实例，通过 ``client`` 参数传给
        ``OpenAI_Chat.__init__()``，绕过 Vanna 库对 ``api_base`` 的限制，
        从而支持任意 OpenAI 兼容的大模型服务（如 DeepSeek、智谱、通义千问等）。
        ``base_url`` 为空时保持原有行为，直接连接 OpenAI 官方 API。

        Args:
            config: 配置字典，包含以下可选键:
                - ``model``: LLM 模型名称
                - ``api_key``: OpenAI API Key
                - ``base_url``: OpenAI 兼容 API 的 base URL（可选）
                - ``path``: ChromaDB 持久化路径
                - ``dialect``: SQL 方言
                - ``temperature``: LLM 生成温度
        """
        config = config or {}
        self.retrieval_service = None
        ChromaDB_VectorStore.__init__(self, config=config)

        # 如果配置了 base_url，预构建带自定义 base_url 的 OpenAI 客户端，
        # 通过 client 参数传入，绕过 OpenAI_Chat 对 api_base 的限制
        base_url = config.get("base_url", "")
        if base_url:
            from openai import OpenAI

            openai_client = OpenAI(
                api_key=config.get("api_key", ""),
                base_url=base_url,
                timeout=config.get("timeout"),
            )
            OpenAI_Chat.__init__(self, client=openai_client, config=config)
        else:
            # 无 base_url 时保持原有行为
            OpenAI_Chat.__init__(self, config=config)

    def submit_prompt(self, prompt, **kwargs) -> str:
        """统一拦截所有 LLM 输出，剥离思考链，确保返回纯净业务正文。"""
        response = OpenAI_Chat.submit_prompt(self, prompt, **kwargs)
        from retrieval_service import strip_model_thinking
        return strip_model_thinking(response)

    def generate_sql(
        self,
        question: str,
        allow_llm_to_see_data: bool = False,
        **kwargs,
    ) -> str:
        """通过可选 RetrievalService 生成 SQL，未启用时沿用 Vanna 实现。"""
        retrieval_service = getattr(self, "retrieval_service", None)
        if retrieval_service is not None and getattr(
            retrieval_service, "enabled", True
        ):
            return retrieval_service.generate_sql(
                question,
                allow_llm_to_see_data=allow_llm_to_see_data,
                **kwargs,
            )
        return VannaBase.generate_sql(
            self,
            question=question,
            allow_llm_to_see_data=allow_llm_to_see_data,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Vanna 实例创建
# ---------------------------------------------------------------------------


def create_vanna(config: Optional[AppConfig] = None) -> VannaBase:
    """创建并返回配置好的 Vanna 实例。

    执行流程:
        1. 加载配置（从 .env 或进程环境变量加载）
        2. 通过 DatabaseAdapterFactory 创建数据库适配器
        3. 初始化 Vanna 实例（ChromaDB + OpenAI）
        4. 动态注入适配器的 run_sql 函数到 Vanna 实例
        5. 返回可用的 VannaBase 实例

    训练数据保存在配置所指向的 Chroma 服务中。

    Args:
        config: 应用配置对象。为 None 时自动从 .env / 进程环境变量加载。

    Returns:
        配置好的 VannaBase 实例，已注入 ``run_sql`` 函数，
        可直接调用 ``vn.ask()``, ``vn.generate_sql()``, ``vn.train()`` 等方法。

    Raises:
        ValueError: 数据库配置不完整或数据库类型不支持。
        ImportError: Vanna 库或数据库驱动未安装。
    """
    # 1. 加载配置
    if config is None:
        config = get_config()

    db_config = config.database
    llm_config = config.llm
    vs_config = config.vector_store
    embedding_config = config.embedding

    logger.info(
        "初始化 Vanna 实例: db_type=%s, llm_model=%s, embedding_model=%s, chroma=%s:%s",
        db_config.type,
        llm_config.model,
        embedding_config.model,
        vs_config.host,
        vs_config.port,
    )
    chroma_client = chromadb.HttpClient(
        host=vs_config.host,
        port=vs_config.port,
        settings=Settings(anonymized_telemetry=False),
    )
    discard_incompatible_training_collections(chroma_client, embedding_config.model)

    # 2. 创建数据库适配器
    adapter: DatabaseAdapter = DatabaseAdapterFactory.create(
        db_type=db_config.type,
        config=db_config.to_dict(),
    )

    # 3. 构建 Vanna 配置字典
    vanna_config: dict = {
        # LLM 配置
        "model": llm_config.model,
        "api_key": llm_config.api_key,
        "base_url": llm_config.base_url,
        "temperature": llm_config.temperature,
        "timeout": llm_config.timeout,
        "client": chroma_client,
        "collection_metadata": {EMBEDDING_MODEL_METADATA_KEY: embedding_config.model},
        "embedding_function": TeiEmbeddingFunction(embedding_config),
        # SQL 方言 — 由适配器决定，影响 LLM 生成 SQL 的语法风格
        "dialect": adapter.dialect,
    }

    # 4. 创建 Vanna 实例
    vn = MultiDbVanna(config=vanna_config)

    # 5. 动态注入 run_sql 函数
    vn.run_sql = adapter.run_sql_func
    vn.run_sql_is_set = True

    from retrieval_service import RetrievalService

    vn.retrieval_service = RetrievalService(
        vn,
        config.retrieval.to_dict(),
    )

    logger.info(
        "Vanna 实例创建成功: dialect=%s, run_sql 已注入",
        adapter.dialect,
    )

    return vn


