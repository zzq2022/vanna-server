# ============================================================
# Vanna MCP Server — Dockerfile
# 多数据库智能问数 MCP 服务（MySQL / PostgreSQL / 达梦 / SQLite / SQL Server）
# ============================================================

FROM python:3.12-slim

# 设置工作目录
WORKDIR /app

# 设置环境变量 — 优化 pip 安装、禁用字节码缓存以减小镜像体积
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LD_LIBRARY_PATH=/usr/lib:/usr/local/lib:$LD_LIBRARY_PATH

# 安装系统级依赖
# - libpq-dev: PostgreSQL 开发库（psycopg2 编译依赖）
# - gcc: C 编译器（部分 Python 包需要编译）
# - curl: 健康检查工具
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ============================================================
# 安装 Python 依赖
# ============================================================
# 先复制 requirements.txt（利用 Docker 层缓存）
COPY requirements.txt .

RUN pip install -r requirements.txt

# ============================================================
# 复制项目源码
# ============================================================
COPY server.py vanna_instance.py config.py database_adapter.py retrieval_service.py embedding.py schema_ddl.py train.py web_server.py ./
COPY data ./data
COPY run.sh ./

# 设置启动脚本权限
RUN chmod +x run.sh

# 创建非 root 用户（安全最佳实践）
RUN useradd -m -u 1000 vanna && mkdir -p /app/chromadb_data && chown -R vanna:vanna /app
USER vanna

# 暴露服务端口：8000 (MCP Server), 8084 (Vanna Web UI)
EXPOSE 8000 8084

# 健康检查 — 通过 MCP 标准 ping 请求检测服务是否正常运行
HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=15s \
    CMD curl -f -s -X POST http://localhost:8000/vanna/mcp -H "Content-Type: application/json" -H "Accept: application/json" -d '{"jsonrpc":"2.0","id":1,"method":"ping"}' || exit 1

# 启动命令 — 使用 uvicorn 多 worker 部署
# server:app 指向 server.py 文件中的 app 变量（Starlette ASGI 应用）
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
