#!/usr/bin/env python3
"""
Vanna Web UI 启动脚本
======================

使用 Vanna 内置的 Flask Web 界面进行可视化问数、SQL生成与 RAG 训练。
集成了本项目已配置的数据库连接、向量库及大模型。

默认访问地址: http://localhost:8084
"""

import os
import sys

from vanna_instance import create_vanna

try:
    from vanna.flask import VannaFlaskApp
except ModuleNotFoundError:
    from vanna.legacy.flask import VannaFlaskApp


def main():
    print("=" * 50)
    print("  正在初始化 Vanna Web UI...")
    print("=" * 50)

    vn = create_vanna()

    port = int(os.getenv("WEB_PORT", "8084"))
    host = os.getenv("WEB_HOST", "0.0.0.0")

    app = VannaFlaskApp(vn)

    print("\n" + "=" * 50)
    print(f"  Vanna Web UI 已启动！")
    print(f"  本地访问地址: http://localhost:{port}")
    print(f"  网络访问地址: http://{host}:{port}")
    print("=" * 50 + "\n")

    app.run(host=host, port=port, use_reloader=False)


if __name__ == "__main__":
    main()

