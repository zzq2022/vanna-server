# ADR 0003: 训练库绑定 embed_proj 的 TEI

训练库只属于一个 Embedding 模型。问数改为使用 `embed_proj` 里的 `bge-large-zh-v1.5` 写入和查询训练库，并用同项目的 `bge-reranker-v2-m3` 重排已召回的 DDL 和文档。这取代了检索设计里「保留 Chroma 默认 Embedding」的决定。

本地 MiniLM 与中文库结构的召回质量不能兼得，两个 compose 项目合并网络也会把模型服务的所有权交到问数服务里。因此 Embedding 服务和 Rerank 服务继续归 `embed_proj`。本机进程用 `127.0.0.1` 的 `8001` 和 `8002`。容器里由 compose 设置 `VANNA_DOCKER_LOOPBACK_ALIAS`，只把这两个地址的环回主机名改成 `host.docker.internal`。检索指令只加在问句的 Embedding 上。超过模型长度的一条训练文本仍是一条，超出部分不进入向量。Rerank 失败时按 Embedding 的原顺序继续生成 SQL。Embedding 服务不可用时，这次训练或查询失败。旧训练库作废；空集合按当前模型重建，已有向量但模型对不上时拒绝启动，避免把另一套向量混进当前训练库。
