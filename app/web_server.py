#!/usr/bin/env python3
"""
Vanna Web UI 启动脚本
======================

使用 Vanna 内置的 Flask Web 界面进行可视化问数、SQL生成与 RAG 训练。
集成了本项目已配置的数据库连接、向量库及大模型。

默认访问地址: http://localhost:8084/vanna/
"""

from werkzeug.middleware.dispatcher import DispatcherMiddleware
from werkzeug.serving import run_simple
from vanna.legacy.flask import VannaFlaskApp

from config import load_web_config
from vanna_instance import create_vanna

WEB_URL_PREFIX = "/vanna"
_STATIC_PATHS = ("/api/v0", "/assets/", "/auth/", "/vanna.svg")
_QUOTE_BYTES = (b'"', b"'", b"`")


def prefix_static_body(body: bytes, content_type: str) -> bytes:
    """把页面和脚本里的绝对路径改到项目前缀下。JSON 正文保持原样。"""
    if "javascript" not in content_type and "html" not in content_type:
        return body
    prefix = WEB_URL_PREFIX.encode("ascii")
    for path in _STATIC_PATHS:
        encoded = path.encode("ascii")
        for quote in _QUOTE_BYTES:
            body = body.replace(quote + encoded, quote + prefix + encoded)
    return body


def _rewrite_static_response(response):
    content_type = response.content_type or ""
    response.set_data(prefix_static_body(response.get_data(), content_type))
    return response


def _root_app(environ, start_response):
    path = environ.get("PATH_INFO", "") or "/"
    if path == "/":
        start_response(
            "302 FOUND",
            [("Location", WEB_URL_PREFIX + "/"), ("Content-Length", "0")],
        )
        return [b""]
    body = b"Not Found"
    start_response(
        "404 NOT FOUND",
        [
            ("Content-Type", "text/plain; charset=utf-8"),
            ("Content-Length", str(len(body))),
        ],
    )
    return [body]


def _normalize_empty_path(wsgi_app):
    def middleware(environ, start_response):
        if not environ.get("PATH_INFO"):
            environ["PATH_INFO"] = "/"
        return wsgi_app(environ, start_response)

    return middleware


def mount_under_prefix(flask_app):
    """把 Flask 挂到 ``/vanna``，根路径跳转到这个前缀。"""
    flask_app.after_request(_rewrite_static_response)
    return DispatcherMiddleware(
        _root_app,
        {WEB_URL_PREFIX: _normalize_empty_path(flask_app)},
    )


def main():
    print("=" * 50)
    print("  正在初始化 Vanna Web UI...")
    print("=" * 50)

    settings = load_web_config()
    host, port = settings.host, settings.port
    vn = create_vanna()
    vanna_app = VannaFlaskApp(vn)
    application = mount_under_prefix(vanna_app.flask_app)

    print("\n" + "=" * 50)
    print("  Vanna Web UI 已启动！")
    print(f"  本地访问地址: http://localhost:{port}{WEB_URL_PREFIX}/")
    print(f"  网络访问地址: http://{host}:{port}{WEB_URL_PREFIX}/")
    print("=" * 50 + "\n")

    run_simple(
        host,
        port,
        application,
        use_reloader=False,
        use_debugger=False,
        threaded=True,
    )


if __name__ == "__main__":
    main()
