"""
多数据库适配器工厂模块。

提供统一的 ``run_sql`` 接口，支持 MySQL、PostgreSQL、
达梦、SQLite、SQL Server 和 Oracle。

采用工厂模式 + 策略模式：``DatabaseAdapterFactory.create(db_type, config)``
根据数据库类型动态创建适配器，每个适配器封装各自的连接逻辑和方言信息。

接口契约:
    from database_adapter import DatabaseAdapterFactory, DatabaseAdapter
    adapter = DatabaseAdapterFactory.create(db_type, config)
    adapter.run_sql_func(sql)  # -> pd.DataFrame
    adapter.dialect             # -> str

使用示例:
    config = {"host": "127.0.0.1", "port": 3306, "database": "vanna",
              "user": "root", "password": "***"}
    adapter = DatabaseAdapterFactory.create("mysql", config)
    df = adapter.run_sql_func("SELECT * FROM users LIMIT 10")
    print(adapter.dialect)  # "MySQL"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class DatabaseAdapter:
    """数据库适配器 — 封装 SQL 执行函数和方言信息。

    Attributes:
        run_sql_func: SQL 执行函数，签名为 ``(sql: str) -> pd.DataFrame``。
            SELECT 语句返回查询结果的 DataFrame；
            非 SELECT 语句返回包含 ``rows_affected`` 列的 DataFrame。
        dialect: SQL 方言标识（如 "MySQL", "PostgreSQL", "DM"），
            用于 Vanna LLM prompt 中告知模型当前数据库方言。
    """

    run_sql_func: Callable[[str], pd.DataFrame]
    dialect: str


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _is_select_query(sql: str) -> bool:
    """判断 SQL 语句是否为查询类型（返回结果集）。

    支持 SELECT、WITH (CTE)、EXPLAIN、SHOW、DESCRIBE 等语句。
    同时支持 SQLite 的 PRAGMA 语句和 SQL Server 的 EXEC / EXECUTE 语句。
    会去除前导注释和空白字符后再判断。

    Args:
        sql: SQL 语句字符串。

    Returns:
        True 如果该语句会返回结果集。
    """
    stripped = sql.strip()
    # 去除前导 SQL 注释（-- 单行和 /* */ 多行）
    while stripped.startswith("--"):
        newline_idx = stripped.find("\n")
        if newline_idx == -1:
            return False
        stripped = stripped[newline_idx:].strip()
    while stripped.startswith("/*"):
        end_idx = stripped.find("*/")
        if end_idx == -1:
            return False
        stripped = stripped[end_idx + 2:].strip()

    upper = stripped.upper()
    select_keywords = (
        "SELECT", "WITH", "EXPLAIN", "SHOW", "DESCRIBE", "DESC",
        "PRAGMA",       # SQLite 元数据查询
        "EXEC",         # SQL Server 存储过程执行
        "EXECUTE",      # SQL Server 存储过程执行（完整形式）
    )
    return any(upper.startswith(kw) for kw in select_keywords)


def _safe_close(cursor: Any, conn: Any) -> None:
    """安全关闭游标和连接，忽略关闭时的异常。

    Args:
        cursor: 数据库游标对象（可为 None）。
        conn: 数据库连接对象（可为 None）。
    """
    try:
        if cursor is not None:
            cursor.close()
    except Exception as e:
        logger.warning("关闭游标时出错: %s", e)
    try:
        if conn is not None:
            conn.close()
    except Exception as e:
        logger.warning("关闭连接时出错: %s", e)


# ---------------------------------------------------------------------------
# 数据库适配器工厂
# ---------------------------------------------------------------------------


class DatabaseAdapterFactory:
    """数据库适配器工厂 — 根据数据库类型和配置创建适配器。

    支持的数据库类型:
        - ``mysql``: MySQL，使用 PyMySQL 驱动
        - ``postgresql``: PostgreSQL，使用 psycopg2 驱动
        - ``dm``: 达梦数据库，使用 dmPython 驱动（Oracle 兼容方言）
        - ``sqlite``: SQLite，使用 Python 标准库 sqlite3 模块（无需额外驱动）
        - ``sqlserver``: SQL Server，使用 pymssql 驱动（纯 Python，无需 ODBC）
        - ``oracle``: Oracle，使用 python-oracledb Thin 驱动
    """

    # 数据库类型 → 默认端口映射
    DEFAULT_PORTS: Dict[str, int] = {
        "mysql": 3306,
        "postgresql": 5432,
        "dm": 5236,
        "sqlite": 0,       # SQLite 无端口，使用文件路径
        "sqlserver": 1433,  # SQL Server 默认端口
    }

    @staticmethod
    def create(db_type: str, config: dict) -> DatabaseAdapter:
        """根据数据库类型和配置创建适配器。

        Args:
            db_type: 数据库类型（不区分大小写），
                可选值: mysql / postgresql / dm / sqlite / sqlserver / oracle。
            config: 连接配置字典，必须包含以下键:
                - ``host``: 主机地址（SQLite 不需要）
                - ``port``: 端口号（可由工厂补全默认值，SQLite 无端口）
                - ``database``: 数据库名（SQLite 为文件路径，Oracle 为服务名）
                - ``user``: 用户名（SQLite 不需要）
                - ``password``: 密码（SQLite 不需要）

        Returns:
            DatabaseAdapter 实例，包含 ``run_sql_func`` 和 ``dialect``。

        Raises:
            ValueError: 不支持的数据库类型，或配置缺少必需字段。
        """
        db_type_lower = db_type.lower().strip()
        creators = {
            "mysql": DatabaseAdapterFactory._create_mysql,
            "postgresql": DatabaseAdapterFactory._create_postgresql,
            "dm": DatabaseAdapterFactory._create_dm,
            "sqlite": DatabaseAdapterFactory._create_sqlite,
            "sqlserver": DatabaseAdapterFactory._create_sqlserver,
            "oracle": DatabaseAdapterFactory._create_oracle,
        }

        creator = creators.get(db_type_lower)
        if creator is None:
            supported = ", ".join(creators.keys())
            raise ValueError(
                f"不支持的数据库类型: '{db_type}'。"
                f"支持的类型: {supported}"
            )

        if db_type_lower in DatabaseAdapterFactory.DEFAULT_PORTS and not config.get("port"):
            config = {**config, "port": DatabaseAdapterFactory.DEFAULT_PORTS[db_type_lower]}

        logger.info(
            "创建数据库适配器: type=%s, host=%s, port=%s, database=%s",
            db_type_lower,
            config.get("host"),
            config.get("port"),
            config.get("database"),
        )

        return creator(config)

    # ------------------------------------------------------------------
    # MySQL 适配器
    # ------------------------------------------------------------------

    @staticmethod
    def _create_mysql(config: dict) -> DatabaseAdapter:
        """创建 MySQL 数据库适配器。

        使用 PyMySQL 驱动，DictCursor 游标，默认端口 3306。

        Args:
            config: 连接配置字典。

        Returns:
            DatabaseAdapter 实例，方言为 "MySQL"。
        """
        import pymysql

        def run_sql(sql: str) -> pd.DataFrame:
            """执行 MySQL SQL 语句。

            Args:
                sql: SQL 语句字符串。

            Returns:
                SELECT 语句返回查询结果 DataFrame；
                非 SELECT 语句返回 ``pd.DataFrame({"rows_affected": [N]})``。
            """
            conn = None
            cursor = None
            try:
                conn = pymysql.connect(
                    host=config["host"],
                    port=int(config.get("port", 3306)),
                    database=config["database"],
                    user=config["user"],
                    password=config["password"],
                    charset="utf8mb4",
                    cursorclass=pymysql.cursors.DictCursor,
                )
                cursor = conn.cursor()
                cursor.execute(sql)

                if _is_select_query(sql):
                    rows = cursor.fetchall()
                    return pd.DataFrame(rows)
                else:
                    conn.commit()
                    return pd.DataFrame({"rows_affected": [cursor.rowcount]})
            finally:
                _safe_close(cursor, conn)

        return DatabaseAdapter(run_sql_func=run_sql, dialect="MySQL")

    # ------------------------------------------------------------------
    # PostgreSQL 适配器
    # ------------------------------------------------------------------

    @staticmethod
    def _create_postgresql(config: dict) -> DatabaseAdapter:
        """创建 PostgreSQL 数据库适配器。

        使用 PyPI 标准 psycopg2 驱动，RealDictCursor 游标，默认端口 5432。

        Args:
            config: 连接配置字典。

        Returns:
            DatabaseAdapter 实例，方言为 "PostgreSQL"。
        """
        import psycopg2
        import psycopg2.extras

        def run_sql(sql: str) -> pd.DataFrame:
            """执行 PostgreSQL SQL 语句。

            Args:
                sql: SQL 语句字符串。

            Returns:
                SELECT 语句返回查询结果 DataFrame；
                非 SELECT 语句返回 ``pd.DataFrame({"rows_affected": [N]})``。
            """
            conn = None
            cursor = None
            try:
                conn = psycopg2.connect(
                    host=config["host"],
                    port=int(config.get("port", 5432)),
                    dbname=config["database"],
                    user=config["user"],
                    password=config["password"],
                )
                cursor = conn.cursor(
                    cursor_factory=psycopg2.extras.RealDictCursor
                )
                cursor.execute(sql)

                if _is_select_query(sql):
                    rows = cursor.fetchall()
                    return pd.DataFrame([dict(r) for r in rows])
                else:
                    conn.commit()
                    return pd.DataFrame({"rows_affected": [cursor.rowcount]})
            finally:
                _safe_close(cursor, conn)

        return DatabaseAdapter(run_sql_func=run_sql, dialect="PostgreSQL")

    # ------------------------------------------------------------------
    # 达梦 (DM) 适配器 — Oracle 兼容方言
    # ------------------------------------------------------------------

    @staticmethod
    def _create_dm(config: dict) -> DatabaseAdapter:
        """创建达梦数据库适配器。

        使用 dmPython 驱动（PyPI 包名 ``dmpython``，导入名 ``dmPython``），
        默认端口 5236，默认用户 SYSDBA。

        .. warning::
            达梦数据库是 **Oracle 兼容**数据库，不是 PostgreSQL 兼容！
            关键方言差异:
                - 伪表: 使用 ``DUAL``（Oracle 风格），而非 PostgreSQL 的无 FROM
                - 分页: 使用 ``ROWNUM`` 或 ``LIMIT``（DM8 扩展支持）
                - 自增列: 使用 ``IDENTITY``（Oracle 风格），而非 ``SERIAL``
                - 函数名: ``SUBSTR`` 而非 ``SUBSTRING``（Oracle 风格）
                - 数据字典: ``ALL_TABLES`` / ``USER_TABLES`` 而非 ``information_schema``
                - 大小写: 默认大写敏感（Oracle 风格）

            Vanna 的 ``dialect`` 设置为 "DM"，LLM 会据此生成 Oracle 兼容 SQL。

        安装方式:
            pip install dmPython  # whl 包内置 DPI 运行时，无需额外配置

        Args:
            config: 连接配置字典。``user`` 未设置时默认为 ``SYSDBA``。

        Returns:
            DatabaseAdapter 实例，方言为 "DM"。
        """
        import dmPython

        # 达梦默认用户为 SYSDBA（大写，Oracle 风格）
        user = config.get("user") or "SYSDBA"

        def run_sql(sql: str) -> pd.DataFrame:
            """执行达梦 SQL 语句（Oracle 兼容方言）。

            Args:
                sql: SQL 语句字符串（Oracle 兼容语法）。

            Returns:
                SELECT 语句返回查询结果 DataFrame；
                非 SELECT 语句返回 ``pd.DataFrame({"rows_affected": [N]})``。
            """
            conn = None
            cursor = None
            try:
                conn = dmPython.connect(
                    user=user,
                    password=config["password"],
                    server=config["host"],
                    port=int(config.get("port", 5236)),
                )
                cursor = conn.cursor()
                cursor.execute(sql)

                if _is_select_query(sql):
                    # dmPython 游标返回 tuple，需从 description 提取列名
                    columns = (
                        [desc[0] for desc in cursor.description]
                        if cursor.description
                        else []
                    )
                    rows = cursor.fetchall()
                    return pd.DataFrame(rows, columns=columns)
                else:
                    conn.commit()
                    return pd.DataFrame({"rows_affected": [cursor.rowcount]})
            finally:
                _safe_close(cursor, conn)

        return DatabaseAdapter(run_sql_func=run_sql, dialect="DM")

    # ------------------------------------------------------------------
    # SQLite 适配器 — Python 标准库
    # ------------------------------------------------------------------

    @staticmethod
    def _create_sqlite(config: dict) -> DatabaseAdapter:
        """创建 SQLite 数据库适配器。

        使用 Python 标准库 ``sqlite3`` 模块，无需安装第三方驱动。
        ``config["database"]`` 字段为 SQLite 文件路径，
        特殊值 ``:memory:`` 表示内存数据库。

        .. note::
            SQLite 是嵌入式数据库，无主机、端口、用户、密码概念。
            仅需 ``database`` 字段（文件路径）即可连接。

            SQLite 方言注意事项:
                - 使用 ``LIMIT`` 分页（与 MySQL 类似）
                - 数据类型较少: INTEGER, TEXT, REAL, BLOB, NULL
                - 无 ``information_schema``，元数据通过 ``sqlite_master`` 查询
                - 日期函数: ``date()``, ``datetime()``, ``strftime()``
                - 支持 ``PRAGMA`` 语句查询数据库元信息

            Vanna 的 ``dialect`` 设置为 "SQLite"，LLM 会据此生成 SQLite 兼容 SQL。

        Args:
            config: 连接配置字典。``database`` 字段为文件路径，
                未设置时默认为 ``:memory:``（内存数据库）。

        Returns:
            DatabaseAdapter 实例，方言为 "SQLite"。
        """
        import sqlite3

        db_path = config.get("database", ":memory:")

        def run_sql(sql: str) -> pd.DataFrame:
            """执行 SQLite SQL 语句。

            Args:
                sql: SQL 语句字符串（SQLite 兼容语法）。

            Returns:
                SELECT 语句返回查询结果 DataFrame；
                非 SELECT 语句返回 ``pd.DataFrame({"rows_affected": [N]})``。
            """
            conn = None
            cursor = None
            try:
                conn = sqlite3.connect(db_path)
                conn.row_factory = sqlite3.Row  # 设置行工厂为 Row 对象
                cursor = conn.cursor()
                cursor.execute(sql)

                if _is_select_query(sql):
                    rows = cursor.fetchall()
                    return pd.DataFrame([dict(r) for r in rows])
                else:
                    conn.commit()
                    return pd.DataFrame({"rows_affected": [cursor.rowcount]})
            finally:
                _safe_close(cursor, conn)

        return DatabaseAdapter(run_sql_func=run_sql, dialect="SQLite")

    # ------------------------------------------------------------------
    # SQL Server 适配器 — pymssql 驱动
    # ------------------------------------------------------------------

    @staticmethod
    def _create_sqlserver(config: dict) -> DatabaseAdapter:
        """创建 SQL Server 数据库适配器。

        使用 ``pymssql`` 驱动（纯 Python 实现，无需系统级 ODBC 驱动），
        默认端口 1433，默认用户 ``sa``。

        .. note::
            pymssql 是纯 Python 驱动，无需安装 ODBC Driver，
            Dockerfile 无需修改即可使用。

            SQL Server 方言注意事项:
                - 使用 ``TOP N`` 而非 ``LIMIT N`` 进行分页
                  （SQL Server 2012+ 也支持 ``OFFSET ... FETCH NEXT``）
                - 使用 ``GETDATE()`` 而非 ``NOW()`` 获取当前时间
                - 使用 ``ISNULL()`` 而非 ``COALESCE()`` 或 ``IFNULL()``
                - 字符串连接使用 ``+`` 运算符
                - 使用方括号 ``[]`` 作为标识符引用
                - 数据字典通过 ``sys.tables``, ``INFORMATION_SCHEMA.TABLES`` 查询
                - 支持 ``EXEC`` / ``EXECUTE`` 语句执行存储过程

            Vanna 的 ``dialect`` 设置为 "SQL Server"，LLM 会据此生成 T-SQL 兼容 SQL。

        安装方式:
            pip install pymssql

        Args:
            config: 连接配置字典。``user`` 未设置时默认为 ``sa``。

        Returns:
            DatabaseAdapter 实例，方言为 "SQL Server"。
        """
        import pymssql

        # SQL Server 默认用户为 sa
        user = config.get("user") or "sa"

        def run_sql(sql: str) -> pd.DataFrame:
            """执行 SQL Server SQL 语句（T-SQL 方言）。

            Args:
                sql: SQL 语句字符串（T-SQL 兼容语法）。

            Returns:
                SELECT 语句返回查询结果 DataFrame；
                非 SELECT 语句返回 ``pd.DataFrame({"rows_affected": [N]})``。
            """
            conn = None
            cursor = None
            try:
                conn = pymssql.connect(
                    server=config["host"],
                    port=int(config.get("port", 1433)),
                    database=config["database"],
                    user=user,
                    password=config["password"],
                    charset="utf8",
                )
                cursor = conn.cursor()
                cursor.execute(sql)

                if _is_select_query(sql):
                    # pymssql 游标返回 tuple，需从 description 提取列名
                    columns = (
                        [desc[0] for desc in cursor.description]
                        if cursor.description
                        else []
                    )
                    rows = cursor.fetchall()
                    return pd.DataFrame(
                        [tuple(row) for row in rows], columns=columns
                    )
                else:
                    conn.commit()
                    return pd.DataFrame({"rows_affected": [cursor.rowcount]})
            finally:
                _safe_close(cursor, conn)

        return DatabaseAdapter(run_sql_func=run_sql, dialect="SQL Server")

    @staticmethod
    def _create_oracle(config: dict) -> DatabaseAdapter:
        """通过服务名连接 Oracle，使用驱动提供的结果集元数据。"""
        import oracledb

        def run_sql(sql: str) -> pd.DataFrame:
            conn = None
            cursor = None
            try:
                conn = oracledb.connect(
                    host=config["host"],
                    port=int(config["port"]),
                    service_name=config["database"],
                    user=config["user"],
                    password=config["password"],
                )
                cursor = conn.cursor()
                cursor.execute(sql.strip().removesuffix(";"), fetch_lobs=False)
                if cursor.description is not None:
                    columns = [column[0] for column in cursor.description]
                    return pd.DataFrame.from_records(cursor.fetchall(), columns=columns)
                conn.commit()
                return pd.DataFrame({"rows_affected": [cursor.rowcount]})
            finally:
                _safe_close(cursor, conn)

        return DatabaseAdapter(run_sql_func=run_sql, dialect="Oracle")
