# ADR 0001: 移除瀚高数据库支持与将 MCP 客户端集成泛化为通用方案

## 状态
**已接受并实施 (Accepted & Implemented)** — 2026-11-16

## 上下文 (Context)
原项目最初包含了针对瀚高数据库（HighGo）的特定适配，包括定制版 psycopg2 驱动包拷贝、libpq.so.5 国密 SM3 认证动态库软链、复杂的 Docker 构建拦截及专用文档说明。同时，项目原本提供了专属于 Hermes-Agent 的配置文件 `hermes-config.yaml`，并以 Hermes 作为主要示例客户端。

然而在实际使用中：
1. 瀚高数据库及 SM3 国密需求已不再需要，其专属驱动与繁琐配置大幅增加了 Docker 构建复杂度与代码冗余；
2. 服务端作为标准的 Streamable HTTP MCP Server，具备服务多种 AI Agent 客户端的能力，单独绑定 `hermes-config.yaml` 会对使用者产生误导。

## 架构决策 (Decision)
1. **删除 `hermes-config.yaml` 专属文件**：消除对单一客户端的专有依赖。
2. **重构文档第 7 节为通用 AI Agent / 客户端接入指南**：
   - 增加对主流 Agent（Cursor、Claude Desktop、Cline / Roo Code、Cherry Studio、Dify 等）的接入配置示例。
   - 保留 Hermes-Agent 作为普通支持客户端之一的说明。
3. **全面清理瀚高（HighGo）所有技术栈**：
   - 从 `database_adapter.py` 彻底移除 `_create_highgo` 适配器及工厂映射，受支持数据库收敛为标准的 5 种（MySQL、PostgreSQL、达梦DM、SQLite、SQL Server）。
   - 从 `config.py`、`run.sh`、`requirements.txt`、`.env.example` 彻底移除所有 HighGo 引用及 SM3 说明，默认回退数据库由 HighGo 调整为 MySQL。
   - 从 `Dockerfile` 和 `docker-compose.yml` 彻底移除 `/home/vanna/highgo-drivers` 拷贝与定制挂载逻辑，恢复为通用的纯净容器镜像。
   - 彻底清理 `README.md` 中的专有章节、架构图与 FAQ。
   - 本地有效凭证与数据库连接配置（如 MySQL 与 MiniMax API Key）严格保留，不受任何清理影响。

## 收益与影响 (Consequences)
- **容器体积与可靠性提升**：Docker 镜像构建不再依赖不存在的外部本地宿主机驱动文件，零外部 C 库拦截，实现一次构建处处运行。
- **定位更加通用**：项目转型为纯粹通用的多数据库智能问数 MCP 服务端，可无缝对接任何标准 MCP 客户端。
- **架构干净清晰**：彻底消除了国密 SM3 认证带来的分支特判逻辑，维护成本大幅下降。

