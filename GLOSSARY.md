# Vanna 问数

把自然语言问题转成可执行 SQL 的服务。它靠训练库回忆库结构，再生成 SQL。

## Language

**业务数据库**：
SQL 实际执行的数据库，由 `DB_TYPE` 和连接配置选定。选择 Oracle 时，`DB_NAME` 表示监听器注册的服务名（`SERVICE_NAME`）。

**训练库**:
一份只属于一个 Embedding 模型的持久化向量集合，里面是 DDL、文档和问句-SQL 示例。一条训练文本对应一条向量；超出该模型能接受的长度时，超出部分不进入这条向量。换 Embedding 模型后，旧训练库作废。
_Avoid_: 数据库, 向量路径

**Embedding**:
把训练文本或问句变成向量的表示。写入训练库和查询训练库必须使用同一个 Embedding 模型。没有它，训练库不能写入，也不能被查询。
_Avoid_: Rerank, 对话模型

**Embedding 服务**:
产出 Embedding 的外部服务。训练库不拥有它，只保存它产出的向量。
_Avoid_: 训练库, 对话模型

**检索指令**:
加在问句上、用来生成该问句 Embedding 的固定前缀。它不是训练文本，不进入训练库。
_Avoid_: 系统提示, prompt

**Rerank**:
按问句相关性，给已经召回的 DDL 和文档再排一次序。它不处理问句-SQL 示例，也不写入训练库。Rerank 失败时，问数仍使用 Embedding 召回的原顺序。
_Avoid_: Embedding

**Rerank 服务**:
给已召回文本打相关性分的外部服务。训练库不拥有它。
_Avoid_: Embedding 服务
