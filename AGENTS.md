# 项目工程规则

## 项目定位

MewHelp 是面向电商售后场景的智能客服。当前实现到第三章“知识库与向量语义检索”：客服通过五个 Function Calling 工具查订单、商品、物流、常见问题并创建人工工单；常见问题改由 Milvus 向量检索、MySQL 读取原文；知识文档一条命令建库，人工客服历史对话可分批挖掘问答对。对话记录、工具调用和结果写入 MySQL，聊天页显示工具徽章。本机另提供 `/kb` 知识库录入页，用于材料清单、切块预览、手工录入、补齐向量化和检索自测。

## 运行

```bash
uv sync
cp .env.example .env   # 仅首次配置；已有 .env 按 README 补新项，保留原配置
docker compose up -d --wait
uv run alembic upgrade head
uv run python -m app.db.seed
uv run python -m app.knowledge.build
# 可选：uv run python -m app.knowledge.mine
uv run uvicorn app.main:app --reload --port 8000
uv run pytest -q
```

浏览器对话页：`http://127.0.0.1:8000/`。知识库录入页：`http://127.0.0.1:8000/kb`。

## 技术栈

Python 3.12（项目环境）、FastAPI、LangChain（langchain-core、langchain-openai）、SQLAlchemy、Alembic、MySQL 8.4（Docker）、Milvus 2.6（Docker，pymilvus）、python-multipart、OpenAI 兼容嵌入接口、pydantic-settings、uv、pytest。聊天模型与嵌入模型都走 OpenAI 兼容协议，配置集中在 `app/config.py`，本地用 `.env`，同名环境变量优先。

## 目录与约定

- `app/`：分层应用代码；模型构造的唯一入口是 `app/model.py`，测试接缝由 `app/routes.py` 导出：`get_model_dep`、`get_database_dep`、`get_tool_registry_dep`、`get_knowledge_dep`、`get_material_store_dep`、`get_vector_tasks_dep`。
- `app/api/`、`app/services/`、`app/repositories/`、`app/tools/`、`app/db/`：接口、编排、读写、工具、数据库五层。
- `app/knowledge/`：文档切分、双写建库、向量化、在线检索、历史对话挖掘与材料文件管理；向量库接口有 Milvus 实现和内存实现，测试不连 Milvus。
- `app/web/`：零构建聊天页和 `/kb` 录入页，由 `app.frontend()` 同源托管；不额外引入 Node 或前端框架。
- `tests/`：不联网的自动化测试，用假模型替换真实上游。
- `docs/`：产品设计与工程技能配置；`docs/adr/`：架构决策记录；`GLOSSARY.md`：领域术语表。
- `.scratch/ch01/`、`.scratch/ch01-web/`、`.scratch/ch02/`、`.scratch/ch03/`：各章 spec、计划和任务卡；`dev-notes/ch01.md` 至 `dev-notes/ch03.md`：开发与验收记录。
- `.scratch/kb-entry/`：知识库录入页 spec、计划、任务卡和验收证据；`dev-notes/kb-entry.md`：开发与真实验收记录。
- `knowledge/`：知识文档与历史对话导出；`migrations/`：Alembic 迁移；`compose.yaml`：本地 MySQL 与 Milvus。
- 文档、代码注释和提交消息使用中文；不提交 `.env`，不把密钥写进日志和错误响应。

## 当前状态

第三章（知识库与向量语义检索）已于 2026-10-21 完成验收。结果与证据见 [第三章开发记录](dev-notes/ch03.md)；此前章节记录保留各章当时的实现。当前使用方式见 [README](README.md)，长期目标见 [产品设计](docs/产品设计.md)。

知识库录入页已于 2026-10-22 完成真实验收。结果、数据快照与证据见 [录入页开发记录](dev-notes/kb-entry.md)；使用方式和运行限制见 [README 的录入页说明](README.md#知识库录入页)。

## Agent skills

### Issue tracker

需求、计划和任务使用本地 Markdown 管理。创建、读取或更新任务前，阅读 [任务跟踪规则](docs/agents/issue-tracker.md)。

### Triage labels

分类任务时使用五个默认分类，见 [分类词汇表](docs/agents/triage-labels.md)。

### Domain docs

本仓库采用单上下文布局。探索业务代码、编写 spec 或设计变更前，按 [领域文档规则](docs/agents/domain.md) 读取术语表和相关 ADR。
