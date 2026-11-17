# RetrievalService 内部接入实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将并发召回与可选 Rerank 接入当前 Vanna MCP 的 `ask` 和 `generate_sql`，保持现有多数据库和 MCP 契约不变。

**Architecture:** 新增 `retrieval_service.py` 作为内部检索策略，持有 `MultiDbVanna` 并负责三路召回、可选精排和 SQL Prompt 生成。`MultiDbVanna.generate_sql` 委托给该服务，Vanna 原有 `ask` 因此自动使用新链路；Rerank 未启用、无 Key、超时或失败时回退原始召回。

**Tech Stack:** Python 3.11、Vanna Legacy API、ChromaDB、requests、ThreadPoolExecutor、unittest。

## Global Constraints

- 不新增公开 MCP Tool。
- 不复制 MySQL 专用字典抽取器，不替换默认 Embedding，不引入 LangGraph。
- 保留 `ask`、`generate_sql`、`run_sql` 的现有签名和返回格式。
- API Key 只从环境变量读取，不写入日志、文档或测试数据。
- 所有生产代码先有失败测试，再实现最小改动。

---

### Task 1: Add failing RetrievalService tests

**Files:**
- Create: `tests/test_retrieval_service.py`
- Read: `vanna_instance.py`, `config.py`

**Interfaces:**
- Tests will consume `RetrievalService.retrieve()` and `RetrievalService.generate_sql()`.
- Tests will define the expected return keys: `question_sql_list`, `ddl_list`, `doc_list`, `stats`.

- [ ] **Step 1: Write tests for disabled Rerank and isolated retrieval failures**

```python
from unittest.mock import Mock

class FakeVanna:
    def get_related_ddl(self, question):
        return ["ddl-1"]

    def get_related_documentation(self, question):
        raise RuntimeError("documentation unavailable")

    def get_similar_question_sql(self, question):
        return [{"question": "q", "sql": "SELECT 1"}]


def test_retrieve_keeps_other_sources_when_one_source_fails():
    service = RetrievalService(FakeVanna(), {"rerank_enabled": False})
    result = service.retrieve("问题")
    assert result["ddl_list"] == ["ddl-1"]
    assert result["doc_list"] == []
    assert result["question_sql_list"][0]["sql"] == "SELECT 1"
    assert result["stats"]["reranked"] is False
```

- [ ] **Step 2: Write tests for successful Rerank and failure fallback**

```python
def test_rerank_reorders_only_ddl_and_docs():
    service = RetrievalService(FakeVannaWithDocs(), {
        "rerank_enabled": True,
        "rerank_api_key": "test-key",
        "max_results": 2,
    })
    service._request_rerank = Mock(return_value=[
        {"index": 1, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.8},
    ])
    result = service.retrieve("问题")
    assert result["ddl_list"] == ["ddl-1"]
    assert result["question_sql_list"][0]["sql"] == "SELECT 1"
    assert result["stats"]["reranked"] is True


def test_rerank_failure_returns_original_context():
    service = RetrievalService(FakeVanna(), {
        "rerank_enabled": True,
        "rerank_api_key": "test-key",
    })
    service._request_rerank = Mock(side_effect=RuntimeError("timeout"))
    result = service.retrieve("问题")
    assert result["ddl_list"] == ["ddl-1"]
    assert result["stats"]["reranked"] is False
```

- [ ] **Step 3: Run the focused tests and verify they fail for missing module**

Run: `python -m unittest tests.test_retrieval_service -v`

Expected: FAIL because `retrieval_service.py` and `RetrievalService` do not exist.

---

### Task 2: Implement RetrievalService

**Files:**
- Create: `retrieval_service.py`
- Modify: `requirements.txt` to declare `requests>=2.31.0`
- Test: `tests/test_retrieval_service.py`

**Interfaces:**
- `RetrievalService(vanna_instance, config=None)`.
- `retrieve(question, options=None) -> dict`.
- `generate_sql(question, allow_llm_to_see_data=False, **kwargs) -> str`.

- [ ] **Step 1: Implement configuration and concurrent retrieval**

```python
class RetrievalService:
    def retrieve(self, question, options=None):
        options = options or {}
        ddl_list, doc_list, question_sql_list = self._retrieve_sources(question)
        stats = {
            "initial_counts": {
                "ddl": len(ddl_list),
                "doc": len(doc_list),
                "sql": len(question_sql_list),
            },
            "reranked": False,
        }
        return {
            "question_sql_list": question_sql_list,
            "ddl_list": ddl_list,
            "doc_list": doc_list,
            "stats": stats,
        }
```

Implement `_retrieve_sources` with `ThreadPoolExecutor(max_workers=3)`, preserve all three result types, and record retrieval timing/counts in `stats`.

- [ ] **Step 2: Implement optional Rerank with safe fallback**

Build a JSON payload containing `model`, `query`, `documents`, and `top_n`; call `requests.post(self.rerank_url, json=payload, headers=headers, timeout=self.rerank_timeout)`. Validate response indices before indexing. Keep Q-SQL ordering unchanged. Any missing key, non-200 response, malformed JSON, timeout, or invalid index returns original DDL/doc lists with `stats["reranked"] = False`.

- [ ] **Step 3: Implement SQL generation compatibility**

Build the prompt with `vn.get_sql_prompt`, call `vn.submit_prompt`, and pass the response through `vn.extract_sql`. Preserve Vanna intermediate SQL behavior: return the existing denial message when `intermediate_sql` is produced and data access is disabled; otherwise run the intermediate SQL and submit a second prompt containing its DataFrame markdown.

- [ ] **Step 4: Run focused tests**

Run: `python -m unittest tests.test_retrieval_service -v`

Expected: PASS.

---

### Task 3: Add retrieval configuration and attach the service

**Files:**
- Modify: `config.py`
- Modify: `vanna_instance.py`
- Modify: `.env.example`
- Test: `tests/test_retrieval_service.py`

**Interfaces:**
- Add `RetrievalConfig` to `AppConfig`.
- `create_vanna()` creates `RetrievalService` and assigns it to `vn.retrieval_service`.
- `MultiDbVanna.generate_sql()` delegates when the service is attached and falls back to the inherited implementation when disabled.

- [ ] **Step 1: Add a failing delegation test**

```python
def test_vanna_delegates_generate_sql_to_retrieval_service():
    vn = MultiDbVanna.__new__(MultiDbVanna)
    vn.retrieval_service = Mock(generate_sql=Mock(return_value="SELECT 1"))
    assert vn.generate_sql("查询") == "SELECT 1"
    vn.retrieval_service.generate_sql.assert_called_once_with(
        "查询", allow_llm_to_see_data=False
    )
```

- [ ] **Step 2: Run the delegation test and verify it fails**

Run: `python -m unittest tests.test_retrieval_service.RetrievalIntegrationTests.test_vanna_delegates_generate_sql_to_retrieval_service -v`

Expected: FAIL because `MultiDbVanna` has no delegation method.

- [ ] **Step 3: Add `RetrievalConfig` and environment loading**

Use defaults `enabled=True`, `rerank_enabled=False`, `rerank_timeout=15`, `max_results=10`. Read `RETRIEVAL_ENABLED`, `RERANK_ENABLED`, `RERANK_BASE_URL`, `RERANK_API_KEY`, `RERANK_MODEL`, `RERANK_TIMEOUT`, and `RERANK_MAX_RESULTS` without logging secret values.

- [ ] **Step 4: Attach the service after Vanna construction**

In `create_vanna`, pass the resolved retrieval settings to `RetrievalService`. The service must be attached after `vn.run_sql` is set, so intermediate SQL generation can execute through the configured database adapter.

- [ ] **Step 5: Implement delegation and run focused tests**

Run: `python -m unittest tests.test_retrieval_service -v`

Expected: PASS.

---

### Task 4: Preserve MCP behavior and verify the full project

**Files:**
- Modify: `README.md` with the new optional environment variables and internal data flow.
- Modify: `.env.example` and `docker-compose.yml` to propagate the optional retrieval settings.
- Modify: `server.py` to make the existing Python 3.11 mock configuration importable.
- Test: `tests/test_retrieval_service.py`

**Interfaces:**
- Existing functions in `server.py` remain unchanged.
- `ask` and `generate_sql` automatically use the attached service through `MultiDbVanna`.

- [ ] **Step 1: Add a test that inherited `ask` reaches the delegated generator**

Use a minimal fake Vanna object or a mocked `MultiDbVanna` to verify the generator receives `allow_llm_to_see_data` from `ask`.

- [ ] **Step 2: Run all current and new tests**

Run: `python -m unittest discover -v`

Expected: PASS for all discovered tests.

- [ ] **Step 3: Run syntax validation**

Run: `python -m py_compile retrieval_service.py config.py vanna_instance.py server.py database_adapter.py`

Expected: exit code 0.

- [ ] **Step 4: Update README**

Document the optional Rerank variables, the fail-open behavior, and that RetrievalService is internal rather than a new MCP Tool.

- [ ] **Step 5: Review the diff and final status**

Run: `git diff -- retrieval_service.py config.py vanna_instance.py README.md tests/test_retrieval_service.py` and `git status --short`.

Expected: only files related to RetrievalService setup and integration are present; this checkout has no Git metadata, so no commit is created.



