"""MySQL 表结构提取：业务说明、字典枚举，并去掉存储引擎噪音。

训练初始化通过现有 ``run_sql`` 读取当前库，不另开一套数据库配置。
"""

from __future__ import annotations

import re
from typing import Any, Callable

import pandas as pd

DICTIONARY_TABLE: str = "va_dictionary_tbl"
DICTIONARY_HEADER: str = (
    f"-- 【关联字典表 {DICTIONARY_TABLE}，字典类型与代码释义】:"
)
_UNSAFE_IDENTIFIER = re.compile(r"[\x00`\r\n]")
_INDEX_LINE = re.compile(r"^(?:UNIQUE\s+)?KEY\s+", re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*(\n\s*\))")
_TABLE_TAIL = re.compile(r"\)\s*([^\);]+);")
_TABLE_COMMENT = re.compile(
    r"COMMENT\s*=\s*('[^']*'|\"[^\"]*\")",
    re.IGNORECASE,
)


def quote_identifier(name: str) -> str:
    """用反引号引用 MySQL 表名。"""
    if not isinstance(name, str) or not name or _UNSAFE_IDENTIFIER.search(name):
        raise ValueError(f"非法表名: {name!r}")
    return f"`{name}`"


def prune_ddl(ddl: str) -> str:
    """去掉普通索引和存储引擎参数，保留字段、注释、主键和外键。"""
    if not ddl or not isinstance(ddl, str):
        return ddl

    lines = []
    for line in ddl.splitlines():
        if _INDEX_LINE.match(line.strip()):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = _TRAILING_COMMA.sub(r"\1", text)

    def _clean_tail(match: re.Match[str]) -> str:
        comment_match = _TABLE_COMMENT.search(match.group(1))
        comment_part = (
            f" COMMENT={comment_match.group(1)}" if comment_match else ""
        )
        return f"){comment_part};"

    text = _TABLE_TAIL.sub(_clean_tail, text, count=1)
    return text.strip()


def compose_table_ddl(
    create_sql: str,
    table_comment: str = "",
    dictionary_text: str = "",
    prune: bool = True,
) -> str:
    """把表注释、建表语句和字典说明合成一条训练文本。"""
    ddl = (create_sql or "").strip()
    if not ddl:
        return ""
    comment = _text(table_comment)
    if comment:
        ddl = f"-- 表业务说明: {comment}\n{ddl}"
    if not ddl.endswith(";"):
        ddl += ";"
    if prune:
        ddl = prune_ddl(ddl)
    dictionary = _text(dictionary_text)
    if dictionary:
        ddl = f"{ddl}\n\n{dictionary}"
    return ddl


def format_dictionary(rows: list[dict[str, Any]]) -> dict[str, str]:
    """按表名聚合 ``va_dictionary_tbl`` 的代码映射。"""
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        table = _text(_value(row, "tbl_name"))
        typecode = _text(_value(row, "dic_typecode"))
        if not table or not typecode:
            continue
        fields = grouped.setdefault(table, {})
        field = fields.setdefault(
            typecode,
            {"typename": _text(_value(row, "dic_typename")), "items": []},
        )
        code = _text(_value(row, "dic_code"))
        label = _text(_value(row, "dic_name"))
        field["items"].append(f"'{code}'({label})")

    rendered: dict[str, str] = {}
    for table, fields in grouped.items():
        lines = [DICTIONARY_HEADER]
        for typecode, info in fields.items():
            items = ", ".join(info["items"])
            lines.append(
                f"-- - 字段 `{typecode}` -> 关联字典类型: '{typecode}' "
                f"({info['typename']}), 代码映射: {items}"
            )
        rendered[table] = "\n".join(lines)
    return rendered


def mysql_table_ddls(run_sql: Callable[[str], pd.DataFrame]) -> list[str]:
    """读取当前 MySQL 库的业务表 DDL。字典表本身不进入训练库。"""
    tables = _records(
        run_sql(
            "SELECT table_name AS table_name, table_comment AS table_comment "
            "FROM information_schema.tables "
            "WHERE table_schema = DATABASE() "
            f"AND table_name <> '{DICTIONARY_TABLE}' "
            "ORDER BY table_name"
        )
    )
    dictionaries = _dictionary_by_table(run_sql)
    ddls: list[str] = []
    for row in tables:
        name = _text(_value(row, "table_name"))
        if not name or name == DICTIONARY_TABLE:
            continue
        created = _records(
            run_sql(f"SHOW CREATE TABLE {quote_identifier(name)}")
        )
        if not created:
            continue
        ddl = compose_table_ddl(
            _create_statement(created[0]),
            _text(_value(row, "table_comment")),
            dictionaries.get(name, ""),
        )
        if ddl:
            ddls.append(ddl)
    return ddls


def _dictionary_by_table(
    run_sql: Callable[[str], pd.DataFrame],
) -> dict[str, str]:
    found = _records(
        run_sql(
            "SELECT table_name AS table_name "
            "FROM information_schema.tables "
            "WHERE table_schema = DATABASE() "
            f"AND table_name = '{DICTIONARY_TABLE}'"
        )
    )
    if not found:
        return {}
    rows = _records(
        run_sql(
            "SELECT tbl_name AS tbl_name, dic_typecode AS dic_typecode, "
            "dic_typename AS dic_typename, dic_code AS dic_code, "
            "dic_name AS dic_name "
            f"FROM {quote_identifier(DICTIONARY_TABLE)} "
            "ORDER BY tbl_name, dic_typecode, id"
        )
    )
    return format_dictionary(rows)


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    return frame.to_dict(orient="records")


def _value(row: dict[str, Any], name: str) -> Any:
    for key, value in row.items():
        if str(key).lower() == name.lower():
            return value
    return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def _create_statement(row: dict[str, Any]) -> str:
    for key, value in row.items():
        if "create" in str(key).lower():
            return _text(value)
    raise RuntimeError("SHOW CREATE TABLE 没有返回建表语句")
