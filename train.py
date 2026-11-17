"""清空训练库，并用当前 MySQL 库的 DDL 与问答样例重新写入。

用法:
    python train.py
    python train.py --excel data/equipment_sql_examples.xlsx

写入走 ``create_vanna``，Embedding 与 Chroma 路径都来自现有配置。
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


def clear_training_store(vanna_instance: Any) -> int:
    """删掉三条训练集合里的向量，保留集合和 Embedding 模型标记。"""
    removed = 0
    for name in TRAINING_COLLECTIONS:
        collection = _vanna_collection(vanna_instance, name)
        payload = collection.get() or {}
        ids = list(payload.get("ids") or [])
        if ids:
            collection.delete(ids=ids)
            removed += len(ids)
    logger.info("训练库已清空，删除 %s 条向量。", removed)
    return removed


def initialize_training(
    vanna_instance: Any,
    workbook: Optional[Path] = None,
    *,
    workbook_required: bool = False,
) -> dict[str, int]:
    """清空后写入 DDL 与 Question-SQL。字典表不单独成条。"""
    if getattr(vanna_instance, "dialect", "") != MYSQL_DIALECT:
        raise ConfigurationError("训练初始化只读取 MySQL 的表结构和字典表")

    removed = clear_training_store(vanna_instance)
    ddls = mysql_table_ddls(vanna_instance.run_sql)
    for ddl in ddls:
        vanna_instance.train(ddl=ddl)
    logger.info("DDL 训练完成，共 %s 张表。", len(ddls))

    path = DEFAULT_QA_WORKBOOK if workbook is None else workbook
    if not path.is_file():
        if workbook_required:
            raise FileNotFoundError(path)
        logger.warning("问答样例不存在，跳过 Question-SQL 训练: %s", path)
        return {"removed": removed, "ddl": len(ddls), "question_sql": 0}

    pairs = question_sql_pairs(path)
    for question, sql in pairs:
        vanna_instance.train(question=question, sql=sql)
    logger.info("Question-SQL 训练完成，共 %s 条，来源 %s。", len(pairs), path)
    return {"removed": removed, "ddl": len(ddls), "question_sql": len(pairs)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="清空训练库，并写入当前 MySQL 库的 DDL 与问答样例"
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
        "训练初始化完成: 清空 %s 条，DDL %s 张，Question-SQL %s 条。",
        summary["removed"],
        summary["ddl"],
        summary["question_sql"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
