# 项目工程规则

## 项目定位

MewHelp 是面向电商售后场景的智能客服。当前完成第二章“聊天里调用业务工具”：客服通过五个 Function Calling 工具查订单、商品、物流、常见问题并创建人工工单；对话记录、工具调用和结果写入 MySQL，聊天页显示工具徽章。

## 运行

```bash
uv sync
cp .env.example .env   # 填 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL、DATABASE_URL
docker compose up -d --wait
uv run alembic upgrade head
uv run python -m app.db.seed
uv run uvicorn app.main:app --reload --port 8000
uv run pytest -q
```

浏览器对话页：`http://127.0.0.1:8000/`。

## 技术栈

Python 3.12、FastAPI、LangChain（langchain-core、langchain-openai）、SQLAlchemy、Alembic、MySQL 8.4（Docker）、pydantic-settings、uv、pytest。模型统一走 OpenAI Chat Completions 协议，配置只从 `.env` 读取。

## 目录与约定

- `app/`：分层应用代码；模型构造的唯一入口是 `app/model.py`，测试接缝是 `app/routes.py` 的 `get_model_dep`、数据库依赖和工具注册表依赖。
- `app/api/`、`app/services/`、`app/repositories/`、`app/tools/`、`app/db/`：接口、编排、读写、工具、数据库五层。
- `app/web/`：零构建聊天页，由 `app.frontend()` 同源托管；不额外引入 Node 或前端框架。
- `tests/`：不联网的自动化测试，用假模型替换真实上游。
- `docs/`：产品设计与工程技能配置；`.scratch/ch01/`、`.scratch/ch02/`：各章 spec、计划和任务卡；`dev-notes/ch01.md`、`dev-notes/ch02.md`：开发过程留痕。
- `migrations/`：Alembic 迁移；`compose.yaml`：本地 MySQL。
- 文档、代码注释和提交消息使用中文；不提交 `.env`，不把密钥写进日志和错误响应。

## 当前状态

第二章已完成并验收：46 个自动化测试通过；真实 MySQL 和真实模型上，查物流、查 FAQ、邮费漏召回、转人工建单均通过，证据见 `dev-notes/ch02.md`。下一步是知识库检索与带引用回答。

## Agent skills

### Issue tracker

需求、计划和任务使用本地 Markdown 管理。创建、读取或更新任务前，阅读 [任务跟踪规则](docs/agents/issue-tracker.md)。

### Triage labels

分类任务时使用五个默认分类，见 [分类词汇表](docs/agents/triage-labels.md)。

### Domain docs

本仓库采用单上下文布局。探索业务代码、编写 spec 或设计变更前，按 [领域文档规则](docs/agents/domain.md) 读取术语表和相关 ADR。
