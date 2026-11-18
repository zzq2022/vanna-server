"""用当前 MySQL 库的 DDL 与问答样例重建训练库。

用法:
    python app/train.py
    python app/train.py --excel app/data/equipment_sql_examples.xlsx

写入走 ``create_vanna``，Embedding 与 Chroma 连接都来自现有配置。
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

from config import ConfigurationError
from embedding import TRAINING_COLLECTIONS, _vanna_collection
from schema_ddl import mysql_table_ddls

logger = logging.getLogger("train")

QUESTION_HEADER_MARKERS: tuple[str, ...] = ("问题", "question")
SQL_HEADER_MARKER: str = "sql"
DEFAULT_QA_WORKBOOK: Path = (
    Path(__file__).resolve().parent / "data" / "equipment_sql_examples.xlsx"
)
MYSQL_DIALECT: str = "MySQL"


def header_indexes(header: Sequence[Any]) -> tuple[int, int]:
    """从首行定位问题和 SQL 列。找不到时沿用前两列。"""
    question_index = 0
    sql_index = 1
    for index, cell in enumerate(header):
        text = str(cell).strip().lower() if cell else ""
        if any(marker in text for marker in QUESTION_HEADER_MARKERS):
            question_index = index
        elif SQL_HEADER_MARKER in text:
            sql_index = index
    return question_index, sql_index


def question_sql_pairs(path: Path) -> list[tuple[str, str]]:
    """读取问答工作簿。空问题或空 SQL 的行不进入训练库。"""
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        rows = list(sheet.iter_rows(values_only=True))
    finally:
        workbook.close()
    if not rows:
        return []

    question_index, sql_index = header_indexes(rows[0])
    needed = max(question_index, sql_index)
    pairs: list[tuple[str, str]] = []
    for row in rows[1:]:
        if row is None or len(row) <= needed:
            continue
        question = "" if row[question_index] is None else str(row[question_index]).strip()
        sql = "" if row[sql_index] is None else str(row[sql_index]).strip()
        if question and sql:
            pairs.append((question, sql))
    return pairs


def initialize_training(
    vanna_instance: Any,
    workbook: Optional[Path] = None,
    *,
    workbook_required: bool = False,
) -> dict[str, int]:
    """写入 DDL 与 Question-SQL 成功后再移除旧条目。"""
    if getattr(vanna_instance, "dialect", "") != MYSQL_DIALECT:
        raise ConfigurationError("训练初始化只读取 MySQL 的表结构和字典表")

    ddls = mysql_table_ddls(vanna_instance.run_sql)
    if not ddls:
        raise ConfigurationError("未读取到可用于训练的 MySQL 表结构")
    path = DEFAULT_QA_WORKBOOK if workbook is None else workbook
    if path.is_file():
        pairs = question_sql_pairs(path)
    else:
        if workbook_required:
            raise FileNotFoundError(path)
        logger.warning("问答样例不存在，跳过 Question-SQL 训练: %s", path)
        pairs = []

    collections = {
        name: _vanna_collection(vanna_instance, name) for name in TRAINING_COLLECTIONS
    }
    previous = {
        name: set(collection.get(include=[])["ids"])
        for name, collection in collections.items()
    }
    written: dict[str, set[str]] = {name: set() for name in collections}
    try:
        for ddl in ddls:
            written["ddl"].add(vanna_instance.train(ddl=ddl))
        for question, sql in pairs:
            written["sql"].add(vanna_instance.train(question=question, sql=sql))
    except Exception:
        for name, collection in collections.items():
            new_ids = written[name] - previous[name]
            if new_ids:
                try:
                    collection.delete(ids=sorted(new_ids))
                except Exception:
                    logger.exception("未能回滚 %s 集合的新条目", name)
        raise

    removed = 0
    for name, collection in collections.items():
        stale_ids = previous[name] - written[name]
        if stale_ids:
            collection.delete(ids=sorted(stale_ids))
            removed += len(stale_ids)
    return {"removed": removed, "ddl": len(ddls), "question_sql": len(pairs)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="用当前 MySQL 库的 DDL 与问答样例重建训练库"
    )
    parser.add_argument(
        "--excel",
        type=Path,
        default=None,
        help=f"问答工作簿，默认 {DEFAULT_QA_WORKBOOK.name}",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    from vanna_instance import create_vanna

    workbook = args.excel
    summary = initialize_training(
        create_vanna(),
        workbook,
        workbook_required=workbook is not None,
    )
    logger.info(
        "训练初始化完成: 移除 %s 条旧记录，DDL %s 张，Question-SQL %s 条。",
        summary["removed"],
        summary["ddl"],
        summary["question_sql"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
