# 项目工程规则

## 项目定位

MewHelp 是面向电商售后场景的智能客服。当前完成第一章“纯对话”：SSE 流式回复、多轮会话、token 预算裁剪、售后信息结构化提取，以及同源托管的聊天页。

## 运行

```bash
uv sync
cp .env.example .env   # 填 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL
uv run uvicorn app.main:app --reload --port 8000
uv run pytest -q
```

浏览器对话页：`http://127.0.0.1:8000/`。

## 技术栈

Python 3.12、FastAPI、LangChain（langchain-core、langchain-openai）、pydantic-settings、uv、pytest。模型统一走 OpenAI Chat Completions 协议，配置只从 `.env` 读取。

## 目录与约定

- `app/`：应用代码；模型构造的唯一入口是 `app/model.py`，测试接缝是 `app/routes.py` 的 `get_model_dep`。
- `app/web/`：零构建聊天页，由 `app.frontend()` 同源托管；不额外引入 Node 或前端框架。
- `tests/`：不联网的自动化测试，用假模型替换真实上游。
- `docs/`：产品设计与工程技能配置；`.scratch/ch01/`：第一章 spec、计划和任务卡；`dev-notes/ch01.md`：开发过程留痕。
- 文档、代码注释和提交消息使用中文；不提交 `.env`，不把密钥写进日志和错误响应。

## 当前状态

第一章已完成并验收：自动化测试和真实模型的流式回复、多轮上下文、结构化提取均通过；聊天页支持流式渲染和连续追问，证据见 `dev-notes/ch01.md`。下一步是知识库检索与带引用回答。

## Agent skills

### Issue tracker

需求、计划和任务使用本地 Markdown 管理。创建、读取或更新任务前，阅读 [任务跟踪规则](docs/agents/issue-tracker.md)。

### Triage labels

分类任务时使用五个默认分类，见 [分类词汇表](docs/agents/triage-labels.md)。

### Domain docs

本仓库采用单上下文布局。探索业务代码、编写 spec 或设计变更前，按 [领域文档规则](docs/agents/domain.md) 读取术语表和相关 ADR。
