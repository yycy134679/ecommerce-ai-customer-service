# 05：真实环境验收与文档

**What to build:** 新接手的人按 README 起 MySQL 和 Milvus、建库、挖知识、启动服务，两条验收全部走通并留痕。

**Blocked by:** [02](02-document-build.md)、[03](03-vector-faq.md)、[04](04-history-mining.md)

**Status:** ready-for-agent

- [x] 浏览器问“邮费是多少”，回答给出运费规定
- [x] 建库中途强行中断，重跑后 pending 补齐，Milvus 实体数等于 knowledge_chunks 行数
- [x] 真实运行挖掘任务，记录抽取、保留、丢弃数量
- [x] 第二章的查物流、退货政策、转人工仍可用
- [x] 全部自动化测试通过，不依赖 Docker、网络或真实模型
- [x] README 运行步骤改为：`docker compose up -d --wait` → `uv run alembic upgrade head` → `uv run python -m app.db.seed` → `uv run python -m app.knowledge.build` →（可选）`uv run python -m app.knowledge.mine` → 启动服务；`.env.example` 补齐新配置的占位值
- [x] AGENTS.md、dev-notes/ch03.md 同步

## 执行记录

2026-10-21 完成并验收。`uv run pytest -q`：80 passed in 2.29s。真实 MySQL、Milvus、嵌入和模型上的四项验收通过：邮费问答命中运费规定；建库中断后 25 条全部补齐（MySQL 25、Milvus 25、pending 0）；挖掘抽取 23 条、保留 13 条、丢弃 10 条（重复 9 组），最终 38 个知识块、Milvus 38、pending 0；第二章查物流、退货政策、转人工通过，工单 `TK20261021000001` 待处理。完整结果与证据见 [dev-notes/ch03.md](../../../dev-notes/ch03.md)。
