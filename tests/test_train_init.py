import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from config import ConfigurationError
from schema_ddl import (
    compose_table_ddl,
    format_dictionary,
    mysql_table_ddls,
    prune_ddl,
)
from train import (
    header_indexes,
    initialize_training,
    question_sql_pairs,
)


RAW_DDL = """CREATE TABLE `equipment` (
  `id` int NOT NULL COMMENT '主键',
  `status` varchar(20) DEFAULT NULL COMMENT '状态',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_status` (`status`),
  KEY `idx_status` (`status`),
  CONSTRAINT `fk_owner` FOREIGN KEY (`id`) REFERENCES `owner` (`id`)
) ENGINE=InnoDB AUTO_INCREMENT=3 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='设备表';"""


class SchemaDdlTests(unittest.TestCase):
    def test_prune_keeps_keys_comments_and_drops_storage_noise(self):
        pruned = prune_ddl(RAW_DDL)

        self.assertIn("PRIMARY KEY (`id`)", pruned)
        self.assertIn("FOREIGN KEY (`id`)", pruned)
        self.assertIn("COMMENT='设备表'", pruned)
        self.assertIn("COMMENT '状态'", pruned)
        self.assertNotIn("UNIQUE KEY", pruned)
        self.assertNotIn("KEY `idx_status`", pruned)
        self.assertNotIn("ENGINE=", pruned)
        self.assertNotIn("AUTO_INCREMENT=", pruned)
        self.assertNotIn("CHARSET=", pruned)
        self.assertNotRegex(pruned, r",\s*\)")

    def test_compose_adds_business_comment_and_dictionary(self):
        dictionary = format_dictionary(
            [
                {
                    "tbl_name": "equipment",
                    "dic_typecode": "status",
                    "dic_typename": "设备状态",
                    "dic_code": "1",
                    "dic_name": "在用",
                }
            ]
        )

        ddl = compose_table_ddl(
            "CREATE TABLE `equipment` (`id` int)",
            "设备台账",
            dictionary["equipment"],
        )

        self.assertTrue(ddl.startswith("-- 表业务说明: 设备台账\n"))
        self.assertIn("CREATE TABLE `equipment`", ddl)
        self.assertIn("'1'(在用)", ddl)
        self.assertIn("va_dictionary_tbl", ddl)

    def test_mysql_table_ddls_skips_dictionary_table_and_attaches_codes(self):
        def run_sql(sql: str) -> pd.DataFrame:
            if "table_name = 'va_dictionary_tbl'" in sql:
                return pd.DataFrame([{"table_name": "va_dictionary_tbl"}])
            if "FROM `va_dictionary_tbl`" in sql:
                return pd.DataFrame(
                    [
                        {
                            "tbl_name": "equipment",
                            "dic_typecode": "status",
                            "dic_typename": "设备状态",
                            "dic_code": "0",
                            "dic_name": "停用",
                        }
                    ]
                )
            if "table_comment" in sql:
                return pd.DataFrame(
                    [
                        {"table_name": "equipment", "table_comment": "设备"},
                        {"table_name": "va_dictionary_tbl", "table_comment": "字典"},
                    ]
                )
            if sql.startswith("SHOW CREATE TABLE"):
                self.assertIn("`equipment`", sql)
                return pd.DataFrame(
                    [
                        {
                            "Table": "equipment",
                            "Create Table": RAW_DDL.rstrip(";"),
                        }
                    ]
                )
            raise AssertionError(sql)

        ddls = mysql_table_ddls(run_sql)

        self.assertEqual(len(ddls), 1)
        self.assertIn("-- 表业务说明: 设备", ddls[0])
        self.assertIn("'0'(停用)", ddls[0])
        self.assertNotIn("ENGINE=", ddls[0])

    def test_missing_dictionary_table_still_returns_ddl(self):
        def run_sql(sql: str) -> pd.DataFrame:
            if "table_name = 'va_dictionary_tbl'" in sql:
                return pd.DataFrame()
            if "table_comment" in sql:
                return pd.DataFrame(
                    [{"table_name": "equipment", "table_comment": ""}]
                )
            if sql.startswith("SHOW CREATE TABLE"):
                return pd.DataFrame(
                    [{"Create Table": "CREATE TABLE `equipment` (`id` int)"}]
                )
            raise AssertionError(sql)

        ddls = mysql_table_ddls(run_sql)

        self.assertEqual(ddls, ["CREATE TABLE `equipment` (`id` int);"])


class _Collection:
    def __init__(self, ids: list[str]) -> None:
        self.ids = list(ids)
        self.deleted: list[str] = []

    def get(self, include) -> dict[str, list[str]]:
        return {"ids": list(self.ids)}

    def delete(self, ids: list[str]) -> None:
        self.deleted.extend(ids)
        self.ids = [value for value in self.ids if value not in ids]


class TrainInitTests(unittest.TestCase):
    def test_schema_read_failure_preserves_training_data(self):
        vn = Mock(dialect='MySQL')
        vn.sql_collection = _Collection(['old-sql'])
        vn.ddl_collection = _Collection(['old-ddl'])
        vn.documentation_collection = _Collection(['old-doc'])

        with patch('train.mysql_table_ddls', side_effect=RuntimeError('database unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'database unavailable'):
                initialize_training(vn)

        self.assertEqual(vn.sql_collection.ids, ['old-sql'])
        self.assertEqual(vn.ddl_collection.ids, ['old-ddl'])
        self.assertEqual(vn.documentation_collection.ids, ['old-doc'])

    def test_embedding_failure_preserves_old_entries_and_removes_new_entries(self):
        vn = Mock(dialect='MySQL')
        vn.sql_collection = _Collection(['old-sql'])
        vn.ddl_collection = _Collection(['old-ddl'])
        vn.documentation_collection = _Collection(['old-doc'])

        def train_ddl(ddl):
            if ddl == 'second':
                raise RuntimeError('embedding unavailable')
            vn.ddl_collection.ids.append('new-ddl')
            return 'new-ddl'

        vn.train.side_effect = train_ddl
        with patch('train.mysql_table_ddls', return_value=['first', 'second']):
            with self.assertRaisesRegex(RuntimeError, 'embedding unavailable'):
                initialize_training(vn)

        self.assertEqual(vn.sql_collection.ids, ['old-sql'])
        self.assertEqual(vn.ddl_collection.ids, ['old-ddl'])
        self.assertEqual(vn.documentation_collection.ids, ['old-doc'])

    def test_header_indexes_and_pairs_skip_blank_rows(self):
        self.assertEqual(header_indexes(["用户问题", "SQL语句"]), (0, 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qa.xlsx"
            import openpyxl

            workbook = openpyxl.Workbook()
            sheet = workbook.active
            sheet.append(["问题", "SQL"])
            sheet.append(["有多少设备", "SELECT COUNT(*) FROM equipment"])
            sheet.append(["", "SELECT 1"])
            sheet.append(["空 SQL", None])
            workbook.save(path)
            workbook.close()

            pairs = question_sql_pairs(path)

        self.assertEqual(
            pairs,
            [("有多少设备", "SELECT COUNT(*) FROM equipment")],
        )

    def test_initialize_replaces_obsolete_entries_and_keeps_existing_matches(self):
        vanna = Mock()
        vanna.dialect = "MySQL"
        vanna.sql_collection = _Collection(["old-sql"])
        vanna.ddl_collection = _Collection(["same-ddl"])
        vanna.documentation_collection = _Collection(["old-doc"])
        vanna.train.side_effect = ["same-ddl", "new-sql"]

        def run_sql(sql: str) -> pd.DataFrame:
            if "table_name = 'va_dictionary_tbl'" in sql:
                return pd.DataFrame()
            if "table_comment" in sql:
                return pd.DataFrame(
                    [{"table_name": "equipment", "table_comment": "设备"}]
                )
            return pd.DataFrame(
                [{"Create Table": "CREATE TABLE `equipment` (`id` int)"}]
            )

        vanna.run_sql.side_effect = run_sql
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qa.xlsx"
            import openpyxl

            workbook = openpyxl.Workbook()
            sheet = workbook.active
            sheet.append(["question", "sql"])
            sheet.append(["设备数量", "SELECT COUNT(*) FROM equipment"])
            workbook.save(path)
            workbook.close()

            summary = initialize_training(vanna, path, workbook_required=True)

        self.assertEqual(vanna.sql_collection.deleted, ["old-sql"])
        self.assertEqual(vanna.ddl_collection.ids, ["same-ddl"])
        self.assertEqual(vanna.documentation_collection.deleted, ["old-doc"])
        self.assertEqual(summary, {"removed": 2, "ddl": 1, "question_sql": 1})
        self.assertEqual(
            vanna.train.call_args_list[0].kwargs["ddl"].splitlines()[0],
            "-- 表业务说明: 设备",
        )
        self.assertEqual(
            vanna.train.call_args_list[1].kwargs,
            {"question": "设备数量", "sql": "SELECT COUNT(*) FROM equipment"},
        )

    def test_non_mysql_dialect_is_rejected(self):
        vanna = Mock()
        vanna.dialect = "PostgreSQL"

        with self.assertRaises(ConfigurationError):
            initialize_training(vanna)

if __name__ == "__main__":
    unittest.main()
