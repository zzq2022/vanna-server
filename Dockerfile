# ============================================================
# Vanna MCP Server — Dockerfile
# 多数据库智能问数 MCP 服务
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
COPY app/ /app/

# 创建非 root 用户（安全最佳实践）
RUN useradd -m -u 1000 vanna && chown -R vanna:vanna /app
USER vanna

HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=15s \
    CMD curl -fsS -X POST "http://127.0.0.1:${MCP_PORT}/vanna/mcp" -H "Content-Type: application/json" -H "Accept: application/json, text/event-stream" -d '{"jsonrpc":"2.0","id":1,"method":"ping"}'

CMD ["python", "server.py"]
