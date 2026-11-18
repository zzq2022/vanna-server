import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from dotenv import dotenv_values
from starlette.testclient import TestClient

template = dotenv_values(Path(__file__).resolve().parents[1] / '.env.example')
with patch.dict('os.environ', template):
    import server


class AskTests(unittest.TestCase):
    def test_lifespan_uses_vanna_factory_and_serves_mcp_ping(self):
        instance = Mock()
        with patch.object(server, 'create_vanna', return_value=instance) as create:
            with TestClient(server.app) as client:
                self.assertIs(server.get_vanna(), instance)
                response = client.post(
                    '/vanna/mcp',
                    headers={'Accept': 'application/json, text/event-stream'},
                    json={'jsonrpc': '2.0', 'id': 1, 'method': 'ping'},
                )

        create.assert_called_once_with()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {'jsonrpc': '2.0', 'id': 1, 'result': {}})

    def test_generation_failure_is_returned_to_the_caller(self):
        vn = Mock()
        vn.generate_sql.side_effect = RuntimeError('retrieval unavailable')

        with patch.object(server, 'get_vanna', return_value=vn):
            result = json.loads(server.ask('total?'))

        self.assertEqual(result.get('error'), 'retrieval unavailable')
        vn.run_sql.assert_not_called()

    def test_training_failure_does_not_hide_successful_query(self):
        vn = Mock()
        vn.generate_sql.return_value = 'SELECT 1'
        vn.run_sql.return_value = pd.DataFrame({'total': [1]})
        vn.train.side_effect = RuntimeError('embedding unavailable')

        with patch.object(server, 'get_vanna', return_value=vn):
            result = json.loads(server.ask('total?', allow_llm_to_see_data=True))

        vn.generate_sql.assert_called_once_with('total?', allow_llm_to_see_data=True)
        vn.run_sql.assert_called_once_with('SELECT 1')
        vn.train.assert_called_once_with(question='total?', sql='SELECT 1')
        self.assertEqual(result['row_count'], 1)
        self.assertEqual(result['sql'], 'SELECT 1')
