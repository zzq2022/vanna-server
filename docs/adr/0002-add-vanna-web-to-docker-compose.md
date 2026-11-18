# ADR 0002: 在 Docker Compose 中引入独立的 Vanna Web UI 服务并共享向量库

## 状态
**已接受并实施 (Accepted & Implemented)** — 2026-11-16

2026-11-18 更新：保留 MCP 与 Web 的入口分离；下文的共享目录方案已由单独的 Chroma HTTP 服务取代。只有 Chroma 服务挂载训练目录，两个入口和本地训练脚本都向同一个服务读写。这样已运行的进程可以检索到另一入口的新样例。

## 上下文 (Context)
原项目在 Docker 环境下仅启动了监听 8000 端口的 `server.py`（FastMCP 服务），使用者在容器化部署后无法直观查看生成的 SQL、进行数据图表渲染以及人工录入 DDL/文档/SQL 进行训练。

用户期望在 Docker 内能同时使用 Vanna 自带的图形化 Web 界面，并且需要明确：
1. 容器内 Web 界面与实际业务数据库的访问机制；
2. 初始状态下向量库的数据状态与训练流转机制。

## 架构决策 (Decision)
1. **双服务解耦编排（方案 A）**：
   在 `docker-compose.yml` 中新增 `vanna-web` 服务，与 `vanna-mcp` 共同运行：
   - `vanna-mcp`（端口 8000）：专供 AI Agent（如 Cursor、Claude Desktop 等）通过 MCP 协议调用。
   - `vanna-web`（端口 8084）：专供业务人员或开发者在浏览器访问图形化界面（`http://localhost:8084`）。
2. **共享同一持久化存储卷（`chromadb_data`）**：
   两个容器共同挂载命名卷 `chromadb_data:/app/chromadb_data`。使用者在 Web 界面中录入或训练的任何 DDL、业务文档与 Question-SQL 示例对，MCP 协议端即时生效；反之 Agent 调用训练工具产生的数据，Web 界面中也可立即查看。
3. **标准网络直连，不进行非标 hack（方案 B）**：
   遵守标准 Docker 网络模型，数据库主机地址（`DB_HOST`）由用户在 `.env` 中按实际网络拓扑配置。
4. **保持初始纯净知识库，支持人工自主训练（方案 B）**：
   ChromaDB 向量存储保持初始状态，不进行自动爬表注入。用户在打开 Web 界面后，通过自带的 Training 界面完全自主可控地录入关键表 DDL 与业务解释。

## 收益与影响 (Consequences)
- **开箱即用的可视化**：执行 `docker-compose up -d` 后，不仅能提供 Agent MCP 能力，还直接交付了完整的可视化问数与图表前端。
- **微服务隔离**：Web 服务与 MCP 服务的进程和日志完全分离，任一服务异常不影响另一方。
- **知识库闭环**：实现了“Web 界面人工标注/训练 + AI Agent 自动化推理调用”使用同一套底层向量数据的标准闭环。

