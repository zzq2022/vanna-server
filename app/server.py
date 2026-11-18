#!/usr/bin/env python3
"""
Vanna MCP Server — 基于 FastMCP 的智能问数 MCP 服务
=====================================================

将 Vanna 的自然语言转 SQL（NL2SQL）能力封装为 MCP (Model Context Protocol) 工具，
支持 HTTP streamable-http 传输，供 Cursor、Claude Desktop、Dify 等 MCP 客户端调用。

架构概述:
    ┌──────────────────────────────────────────────────────┐
    │              Starlette ASGI 应用                      │
    │  ┌────────────────────────────────────────────────┐  │
    │  │  CORSMiddleware (暴露 Mcp-Session-Id)          │  │
    │  │  ┌──────────────────────────────────────────┐  │  │
    │  │  │  Mount("/vanna") → mcp.streamable_http   │  │  │
    │  │  │  ┌────────────────────────────────────┐  │  │  │
    │  │  │  │  FastMCP("VannaMCP")              │  │  │  │
    │  │  │  │  ├── 8 个 @mcp.tool()             │  │  │  │
    │  │  │  │  ├── 1 个 @mcp.resource()         │  │  │  │
    │  │  │  │  └── stateless_http + json_resp   │  │  │  │
    │  │  │  └────────────────────────────────────┘  │  │  │
    │  │  └──────────────────────────────────────────┘  │  │
    │  └────────────────────────────────────────────────┘  │
    │  lifespan: 创建/销毁 Vanna 全局实例                   │
    └──────────────────────────────────────────────────────┘

MCP 端点: http://<host>:<port>/vanna/mcp

启动方式:
    方式1 (开发):  python server.py
    方式2 (生产):  uvicorn server:app --host 0.0.0.0 --port 8000 --workers 4
    方式3 (脚本):  ./run.sh

依赖:
    - mcp (MCP Python SDK, FastMCP)
    - starlette (ASGI 框架)
    - uvicorn (ASGI 服务器)
    - vanna (Vanna NL2SQL 库)
    - pandas (数据处理)

配置:
    所有 MCP Server 配置 (host/port/stateless/json_response/max_request_body_size)
    通过 config.py 的 MCPConfig 统一管理, 从 .env 或进程环境变量加载。

作者: backend-dev-2
日期: 2026-09-23
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
import traceback
from typing import Any, Optional

from config import get_config
from vanna_instance import create_vanna

# ============================================================================
# 日志配置
# ============================================================================
logger = logging.getLogger("vanna-mcp-server")
logger.setLevel(logging.INFO)

if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_handler)

logger.info("Initializing Vanna MCP Server...")

# ============================================================================
# 全局 Vanna 实例持有器
# ============================================================================
# Vanna 实例在应用启动时通过 lifespan 全局创建, 所有请求共享。
# 在 stateless_http 模式下, 每个请求独立处理, 但共享同一个 Vanna 实例
# (包括 ChromaDB 向量存储和训练数据)。
_vanna_instance: Optional[Any] = None


def get_vanna() -> Any:
    """获取全局 Vanna 实例。

    Vanna 实例在应用启动时通过 lifespan 创建。
    如果实例未初始化, 抛出 RuntimeError。

    Returns:
        Vanna 实例 (VannaBase 子类)

    Raises:
        RuntimeError: Vanna 实例未初始化
    """
    if _vanna_instance is None:
        raise RuntimeError(
            "Vanna instance not initialized. "
            "Ensure the server has started properly via lifespan."
        )
    return _vanna_instance


def _format_error(error: Exception) -> str:
    """格式化错误信息为 JSON 字符串。

    Args:
        error: 捕获的异常

    Returns:
        JSON 格式的错误信息, 包含 error_type 和 error_message
    """
    return json.dumps(
        {
            "error": str(error),
            "error_type": type(error).__name__,
        },
        ensure_ascii=False,
    )


# ============================================================================
# MCP Server 创建
# ============================================================================
from mcp.server.fastmcp import FastMCP

# 从 config.py 加载 MCP 配置（由 .env / 进程环境变量提供）
_mcp_config = get_config().mcp

# 推荐生产配置: 无状态 HTTP + JSON 响应
# - stateless_http=True: 每个请求独立处理, 无会话状态, 支持水平扩展
# - json_response=True: 使用 JSON 响应而非 SSE 流式, 简化客户端处理
# - max_request_body_size=8MB: 支持大 DDL 训练数据传输
# - streamable_http_path="/mcp": MCP 端点路径 (挂载到 /vanna 后完整路径为 /vanna/mcp)
mcp = FastMCP(
    name="VannaMCP",
    stateless_http=_mcp_config.stateless,
    json_response=_mcp_config.json_response,
    host=_mcp_config.host,
    port=_mcp_config.port,
    streamable_http_path="/mcp",
    max_request_body_size=_mcp_config.max_request_body_size,
)

logger.info(
    "FastMCP configured: stateless_http=%s, json_response=%s, "
    "host=%s, port=%d, max_request_body_size=%dMB, streamable_http_path=/mcp",
    _mcp_config.stateless,
    _mcp_config.json_response,
    _mcp_config.host,
    _mcp_config.port,
    _mcp_config.max_request_body_size // (1024 * 1024),
)


# ============================================================================
# MCP Tools — 9 个工具
# ============================================================================

@mcp.tool()
def ask(question: str, allow_llm_to_see_data: bool = False) -> str:
    """Ask a question in natural language and get SQL + query results.

    This is the primary entry point for intelligent data querying.
    It generates SQL from the question, executes it, and optionally
    auto-trains Vanna with the result.

    Args:
        question: Natural language question about your data.
            Example: "What are the top 10 customers by sales?"
        allow_llm_to_see_data: If True, allows the LLM to introspect
            query results for generating more complex SQL. Use with
            caution for sensitive data. Defaults to False.

    Returns:
        JSON string with the following structure:
        {
            "sql": "SELECT ...",           // Generated SQL query
            "results": "| col1 | col2 |",  // Query results as markdown table
            "row_count": 42                // Number of rows returned
        }
        On error, returns: {"error": "...", "error_type": "..."}
    """
    logger.info("Tool 'ask' called: question='%s', allow_llm_to_see_data=%s", question, allow_llm_to_see_data)
    try:
        vn = get_vanna()
        sql = vn.generate_sql(question, allow_llm_to_see_data=allow_llm_to_see_data)
        if not sql or not sql.strip():
            raise ValueError("No SQL was generated")
        df = vn.run_sql(sql)
        if df is None:
            raise RuntimeError("SQL execution did not return a result")
        if not df.empty:
            try:
                vn.train(question=question, sql=sql)
            except Exception:
                logger.warning("Auto-training failed after a successful query", exc_info=True)

        result = {
            "sql": sql,
            "results": df.to_markdown(),
            "row_count": len(df),
        }
        logger.info("Tool 'ask' succeeded: sql=%s, row_count=%s", sql[:80] if sql else "None", result["row_count"])
        return json.dumps(result, ensure_ascii=False, default=str)
    except Exception as e:
        logger.error("Tool 'ask' failed: %s\n%s", e, traceback.format_exc())
        return _format_error(e)


@mcp.tool()
def generate_sql(question: str) -> str:
    """Generate a SQL query from a natural language question.

    Uses Vanna's RAG (Retrieval-Augmented Generation) pipeline:
    1. Retrieves similar question-SQL pairs from training data
    2. Retrieves relevant DDL (table structures)
    3. Retrieves relevant documentation
    4. Constructs a prompt and calls the LLM to generate SQL

    Note: This only generates SQL without executing it. Use 'run_sql'
    to execute, or 'ask' for the complete flow.

    Args:
        question: Natural language question.
            Example: "Show me monthly revenue for 2024"

    Returns:
        SQL query string (e.g., "SELECT SUM(amount) FROM orders WHERE ...")
        On error, returns: {"error": "...", "error_type": "..."}
    """
    logger.info("Tool 'generate_sql' called: question='%s'", question)
    try:
        vn = get_vanna()
        sql = vn.generate_sql(question=question)
        logger.info("Tool 'generate_sql' succeeded: sql=%s", sql[:80] if sql else "None")
        return sql
    except Exception as e:
        logger.error("Tool 'generate_sql' failed: %s\n%s", e, traceback.format_exc())
        return _format_error(e)


@mcp.tool()
def run_sql(sql: str) -> str:
    """Execute a SQL query and return results as a markdown table.

    Executes the given SQL against the configured database (瀚高/PostgreSQL/
    MySQL/达梦) and returns the results formatted as a markdown table.

    Only SELECT queries return data; non-SELECT queries (INSERT, UPDATE,
    DELETE, etc.) return the number of affected rows.

    Args:
        sql: SQL query to execute.
            Example: "SELECT * FROM customers LIMIT 10"

    Returns:
        Query results as a markdown table string.
        For non-SELECT queries, returns a table with rows_affected count.
        On error, returns: {"error": "...", "error_type": "..."}
    """
    logger.info("Tool 'run_sql' called: sql=%s", sql[:80] if sql else "None")
    try:
        vn = get_vanna()
        df = vn.run_sql(sql)
        if df is not None:
            result = df.to_markdown()
        else:
            result = "Query executed. No results returned."
        logger.info("Tool 'run_sql' succeeded: rows=%d", len(df) if df is not None else 0)
        return result
    except Exception as e:
        logger.error("Tool 'run_sql' failed: %s\n%s", e, traceback.format_exc())
        return _format_error(e)


@mcp.tool()
def train_sql(question: str, sql: str) -> str:
    """Train Vanna with a question-SQL pair for better RAG.

    Adds the question-SQL pair to Vanna's ChromaDB vector store.
    Future queries with similar questions will retrieve this example
    to improve SQL generation quality.

    Args:
        question: Natural language question.
            Example: "What is the total revenue by month?"
        sql: The correct SQL query for the question.
            Example: "SELECT DATE_TRUNC('month', order_date), SUM(amount) FROM orders GROUP BY 1"

    Returns:
        Training data ID (e.g., "abc123-sql").
        On error, returns: {"error": "...", "error_type": "..."}
    """
    logger.info("Tool 'train_sql' called: question='%s', sql=%s", question, sql[:80] if sql else "None")
    try:
        vn = get_vanna()
        training_id = vn.train(question=question, sql=sql)
        logger.info("Tool 'train_sql' succeeded: id=%s", training_id)
        return training_id
    except Exception as e:
        logger.error("Tool 'train_sql' failed: %s\n%s", e, traceback.format_exc())
        return _format_error(e)


@mcp.tool()
def train_ddl(ddl: str) -> str:
    """Train Vanna with DDL (Data Definition Language) statements.

    Provides Vanna with table structure information. DDL statements
    (CREATE TABLE, CREATE VIEW, etc.) help the LLM understand the
    database schema for generating accurate SQL.

    Args:
        ddl: DDL statement string.
            Example: "CREATE TABLE customers (id SERIAL PRIMARY KEY, name VARCHAR(100), email VARCHAR(255))"

    Returns:
        Training data ID (e.g., "def456-ddl").
        On error, returns: {"error": "...", "error_type": "..."}
    """
    logger.info("Tool 'train_ddl' called: ddl_length=%d", len(ddl) if ddl else 0)
    try:
        vn = get_vanna()
        training_id = vn.train(ddl=ddl)
        logger.info("Tool 'train_ddl' succeeded: id=%s", training_id)
        return training_id
    except Exception as e:
        logger.error("Tool 'train_ddl' failed: %s\n%s", e, traceback.format_exc())
        return _format_error(e)


@mcp.tool()
def train_documentation(documentation: str) -> str:
    """Train Vanna with documentation text.

    Provides Vanna with business context, table descriptions, data
    dictionaries, or any textual information that helps the LLM
    understand the data better.

    Args:
        documentation: Documentation text about tables, business rules, etc.
            Example: "The customers table contains all registered users. The status column can be 'active', 'inactive', or 'suspended'."

    Returns:
        Training data ID (e.g., "ghi789-doc").
        On error, returns: {"error": "...", "error_type": "..."}
    """
    logger.info("Tool 'train_documentation' called: doc_length=%d", len(documentation) if documentation else 0)
    try:
        vn = get_vanna()
        training_id = vn.train(documentation=documentation)
        logger.info("Tool 'train_documentation' succeeded: id=%s", training_id)
        return training_id
    except Exception as e:
        logger.error("Tool 'train_documentation' failed: %s\n%s", e, traceback.format_exc())
        return _format_error(e)


@mcp.tool()
def get_training_data() -> str:
    """Get all training data (DDL, documentation, question-SQL pairs).

    Retrieves all training data stored in Vanna's ChromaDB vector store,
    including DDL statements, documentation, and question-SQL pairs.

    Args:
        No parameters required.

    Returns:
        JSON string array of training data entries. Each entry contains:
        - id: Training data ID (e.g., "abc123-sql")
        - training_data_type: Type ("sql", "ddl", or "documentation")
        - question: The question (for SQL pairs)
        - sql: The SQL query (for SQL pairs)
        - ddl: The DDL statement (for DDL entries)
        - documentation: The documentation text (for documentation entries)
        On error, returns: {"error": "...", "error_type": "..."}
    """
    logger.info("Tool 'get_training_data' called")
    try:
        vn = get_vanna()
        df = vn.get_training_data()
        if df is not None:
            result = df.to_json(orient="records")
        else:
            result = "[]"
        logger.info("Tool 'get_training_data' succeeded: entries=%d", len(df) if df is not None else 0)
        return result
    except Exception as e:
        logger.error("Tool 'get_training_data' failed: %s\n%s", e, traceback.format_exc())
        return _format_error(e)


@mcp.tool()
def generate_question(sql: str) -> str:
    """Generate a natural language question from a SQL query.

    Reverse-engineers a natural language question from a SQL query.
    Useful for auto-generating training data from existing SQL queries.

    Args:
        sql: SQL query to generate a question for.
            Example: "SELECT COUNT(*) FROM orders WHERE status = 'pending'"

    Returns:
        Generated question string.
            Example: "How many pending orders are there?"
        On error, returns: {"error": "...", "error_type": "..."}
    """
    logger.info("Tool 'generate_question' called: sql=%s", sql[:80] if sql else "None")
    try:
        vn = get_vanna()
        question = vn.generate_question(sql=sql)
        logger.info("Tool 'generate_question' succeeded: question=%s", question)
        return question
    except Exception as e:
        logger.error("Tool 'generate_question' failed: %s\n%s", e, traceback.format_exc())
        return _format_error(e)


# ============================================================================
# MCP Resources
# ============================================================================

@mcp.resource("vanna://training-data")
def training_data_resource() -> str:
    """All training data as JSON.

    Returns all training data (DDL, documentation, question-SQL pairs)
    stored in Vanna's ChromaDB vector store as a JSON string.

    This resource allows MCP clients to inspect the current training
    data without calling the get_training_data tool.

    Returns:
        JSON string array of all training data entries.
    """
    logger.info("Resource 'vanna://training-data' accessed")
    try:
        vn = get_vanna()
        df = vn.get_training_data()
        if df is not None:
            return df.to_json(orient="records")
        return "[]"
    except Exception as e:
        logger.error("Resource 'vanna://training-data' failed: %s", e)
        return _format_error(e)


# ============================================================================
# Starlette ASGI 应用 + Lifespan 管理
# ============================================================================
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.middleware.cors import CORSMiddleware


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    """管理 Vanna 实例和 MCP 会话的生命周期。

    在应用启动时:
        1. 创建全局 Vanna 实例 (含数据库连接、ChromaDB 初始化、LLM 配置)
        2. 启动 MCP 会话管理器

    在应用关闭时:
        1. 停止 MCP 会话管理器
        2. 清理 Vanna 实例引用

    Args:
        app: Starlette ASGI 应用实例
    """
    global _vanna_instance

    logger.info("Lifespan: creating Vanna instance...")
    try:
        # create_vanna() 默认从 get_config() 加载配置 (.env / 进程环境变量)
        # 也可传入显式 AppConfig: create_vanna(config=app_config)
        _vanna_instance = create_vanna()
        logger.info(
            "Lifespan: Vanna instance created successfully (dialect=%s, run_sql_is_set=%s)",
            getattr(_vanna_instance, "dialect", "unknown"),
            getattr(_vanna_instance, "run_sql_is_set", False),
        )
    except Exception as e:
        logger.error("Lifespan: failed to create Vanna instance: %s\n%s", e, traceback.format_exc())
        raise

    # 启动 MCP 会话管理器 (即使在 stateless 模式下也需要初始化)
    async with mcp.session_manager.run():
        logger.info("Lifespan: MCP session manager started")
        yield
        logger.info("Lifespan: shutting down...")

    # 清理
    _vanna_instance = None
    logger.info("Lifespan: Vanna instance cleaned up")


# 创建 Starlette ASGI 应用
# MCP 端点挂载到 /vanna 路径, 内部 streamable_http_path=/mcp
# 完整端点: http://<host>:<port>/vanna/mcp
app = Starlette(
    routes=[
        Mount("/vanna", app=mcp.streamable_http_app()),
    ],
    lifespan=lifespan,
)

# CORS 中间件配置 — 允许浏览器客户端访问
# 必须暴露 Mcp-Session-Id 头部, 否则 MCP 客户端无法获取会话 ID
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制为具体域名
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Mcp-Session-Id"],
)

logger.info("Starlette ASGI app configured: mount=/vanna, endpoint=/vanna/mcp, CORS=enabled")


# ============================================================================
# 启动入口
# ============================================================================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app" if _mcp_config.workers > 1 else app,
        host=_mcp_config.host,
        port=_mcp_config.port,
        workers=_mcp_config.workers,
    )
