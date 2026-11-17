# RetrievalService 内部接入设计

**日期：** 2026-11-16

## 目标

将 `vanna-rerank` 的并发召回与可选 Rerank 能力接入 `vanna-server` 的现有问数链路，使 MCP 的 `ask` 和 `generate_sql` 自动使用精排后的上下文，同时保留现有多数据库、MCP 返回格式和 Vanna 的中间查询能力。

## 非目标

- 不新增公开 MCP Tool。
- 不接入 MySQL 专用 `va_dictionary_tbl` 自动抽取。
- 不替换当前默认 Embedding 实现。
- 不引入 LangGraph 自愈工作流；本次只接入 RetrievalService，避免同时改变失败恢复语义。
- 不改变 `run_sql` 当前允许执行非 SELECT 语句的既有契约。

## 架构

新增内部 `retrieval_service.py`，服务持有当前 `MultiDbVanna` 实例，并提供：

- `retrieve(question, options=None)`：并发调用 `get_related_ddl`、`get_related_documentation`、`get_similar_question_sql`；当 Rerank 启用且配置了 API Key 时，对 DDL 和文档进行二阶段精排；异常或超时则返回原始召回结果。
- `generate_sql(question, allow_llm_to_see_data=False, **kwargs)`：使用上述召回结果调用当前 Vanna 的 `get_sql_prompt`、`submit_prompt` 和 `extract_sql`，保留 Vanna 的中间 SQL 数据探查语义。

`MultiDbVanna` 增加可选 `retrieval_service` 属性和 `generate_sql` 委托逻辑。`create_vanna` 在构造实例后创建并挂载 `RetrievalService`。因为 Vanna 的 `ask` 内部调用 `self.generate_sql`，因此 `ask` 会自动获得新检索链路，同时保持自动训练、可视化参数和 MCP 工具签名不变。

## 配置

在 `config.py` 增加 `RetrievalConfig`，并纳入 `AppConfig`：

- `enabled`：是否启用 RetrievalService，默认 `true`。
- `rerank_enabled`：是否调用 Rerank API，默认 `false`，避免未配置密钥时误发请求。
- `rerank_base_url`、`rerank_api_key`、`rerank_model`、`rerank_timeout`、`max_results`。

环境变量使用 `RETRIEVAL_ENABLED`、`RERANK_ENABLED`、`RERANK_BASE_URL`、`RERANK_API_KEY`、`RERANK_MODEL`、`RERANK_TIMEOUT`、`RERANK_MAX_RESULTS`。API Key 只从环境变量读取，不写入仓库文件或日志。

## 数据流

```text
MCP ask / generate_sql
        |
        v
MultiDbVanna.generate_sql
        |
        v
RetrievalService.generate_sql
        |
        +--> 并发三路召回：DDL / documentation / question-SQL
        |
        +--> 可选 Rerank：只处理 DDL + documentation
        |       失败、超时、无 Key -> 原始召回
        |
        +--> Vanna.get_sql_prompt -> submit_prompt -> extract_sql
        |
        +--> Vanna.ask 继续执行、自动训练和可视化
```

## 错误处理

- 单路召回失败时，该路使用空列表，其余召回继续；整体检索不因一条向量查询失败而中断。
- Rerank 请求使用配置的超时；非 200、响应格式错误或索引越界均记录警告并回退原始 DDL/文档。
- Rerank 不可用不影响 SQL 生成；日志只记录错误类型和耗时，不记录 API Key。
- 生成 SQL 的异常继续由现有 MCP `_format_error` 处理。

## 测试验收标准

- 无 Rerank 配置时，`retrieve` 返回三路原始召回结果，且不发 HTTP 请求。
- Rerank 成功时，DDL 和文档按返回索引重排，Q-SQL 样例保持原始顺序。
- Rerank 请求失败时，检索结果与未启用 Rerank 时一致。
- `MultiDbVanna.generate_sql` 调用挂载服务，并将 `allow_llm_to_see_data` 传递给中间 SQL 逻辑。
- 现有 MCP 工具签名不变；当前项目和新增测试通过。

## 兼容性决策

本次不复制 `vanna-rerank` 的 MySQL 专用 DDL 抽取器、不覆盖数据库适配器、不引入 Flask 层。后续若需要字典注入或自愈工作流，分别作为独立设计处理。
