import unittest
from unittest.mock import Mock, patch

from database_adapter import DatabaseAdapterFactory


class OracleAdapterTests(unittest.TestCase):
    def setUp(self):
        self.driver = Mock()
        self.conn = self.driver.connect.return_value
        self.cursor = self.conn.cursor.return_value
        driver_patch = patch.dict('sys.modules', {'oracledb': self.driver})
        driver_patch.start()
        self.addCleanup(driver_patch.stop)
        self.adapter = DatabaseAdapterFactory.create('oracle', {
            'host': 'oracle.test', 'port': 31521, 'database': 'salespdb',
            'user': 'test-user', 'password': 'test-password',
        })

    def test_query_uses_service_name_and_preserves_columns(self):
        self.cursor.description = [('TOTAL',)]
        self.cursor.fetchall.return_value = [(1,)]

        result = self.adapter.run_sql_func('SELECT 1 AS TOTAL FROM DUAL; ')

        self.assertEqual(self.adapter.dialect, 'Oracle')
        self.driver.connect.assert_called_once_with(
            host='oracle.test', port=31521, service_name='salespdb',
            user='test-user', password='test-password',
        )
        self.cursor.execute.assert_called_once_with('SELECT 1 AS TOTAL FROM DUAL', fetch_lobs=False)
        self.assertEqual(result.to_dict(orient='records'), [{'TOTAL': 1}])
        self.conn.commit.assert_not_called()
        self.cursor.close.assert_called_once()
        self.conn.close.assert_called_once()

    def test_statement_without_result_set_commits(self):
        self.cursor.description = None
        self.cursor.rowcount = 2

        result = self.adapter.run_sql_func('UPDATE sample SET flag = 1')

        self.assertEqual(result.to_dict(orient='records'), [{'rows_affected': 2}])
        self.conn.commit.assert_called_once()
        self.cursor.fetchall.assert_not_called()

    def test_execution_error_closes_resources(self):
        self.cursor.execute.side_effect = RuntimeError('execution failed')

        with self.assertRaisesRegex(RuntimeError, 'execution failed'):
            self.adapter.run_sql_func('SELECT 1 FROM DUAL')

        self.conn.commit.assert_not_called()
        self.cursor.close.assert_called_once()
        self.conn.close.assert_called_once()
