import json
import unittest

from flask import Flask, jsonify
from werkzeug.test import Client

from web_server import WEB_URL_PREFIX, mount_under_prefix, prefix_static_body


def _sample_app() -> Flask:
    app = Flask("prefix-test")

    @app.route("/")
    def index():
        return (
            '<script src="/assets/index.js"></script>'
            "<script>fetch(`/api/v0/${name}`)</script>"
        )

    @app.route("/api/v0/get_training_data")
    def training_data():
        return jsonify({"sql": "SELECT '/api/v0/keep'"})

    return app


class WebPrefixTests(unittest.TestCase):
    def test_prefix_static_body_skips_json(self):
        body = b'{"sql": "SELECT \'/api/v0/keep\'"}'
        self.assertEqual(prefix_static_body(body, "application/json"), body)

    def test_prefix_static_body_rewrites_html_and_script_paths(self):
        body = (
            b'<script src="/assets/index.js"></script>'
            b"fetch(`/api/v0/${name}`)"
            b'href="/auth/logout" src="/vanna.svg"'
        )
        rewritten = prefix_static_body(body, "text/html")
        self.assertIn(b'"/vanna/assets/index.js"', rewritten)
        self.assertIn(b"`/vanna/api/v0/${name}`", rewritten)
        self.assertIn(b'"/vanna/auth/logout"', rewritten)
        self.assertIn(b'"/vanna/vanna.svg"', rewritten)

    def test_mount_redirects_root_and_serves_prefixed_page(self):
        client = Client(mount_under_prefix(_sample_app()))

        root = client.get("/")
        self.assertEqual(root.status_code, 302)
        self.assertEqual(root.headers["Location"], WEB_URL_PREFIX + "/")

        page = client.get(WEB_URL_PREFIX + "/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b'"/vanna/assets/index.js"', page.get_data())
        self.assertIn(b"`/vanna/api/v0/${name}`", page.get_data())

        data = client.get(WEB_URL_PREFIX + "/api/v0/get_training_data")
        payload = json.loads(data.get_data())
        self.assertEqual(payload["sql"], "SELECT '/api/v0/keep'")

        missing = client.get("/other")
        self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
