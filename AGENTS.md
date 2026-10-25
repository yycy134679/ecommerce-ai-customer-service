# 项目工程规则

## 项目定位

MewHelp 是面向电商售后的智能客服。第七章用唯一的 LangGraph 图补全指代、分流八类意图，并以三层上下文保留长会话；退款售后先查订单和政策，缺订单号时暂停并让顾客点选。使用方式、接口和配置见 [README](README.md)，长期目标见 [产品设计](docs/产品设计.md)。

## 运行

```bash
uv sync
cp .env.example .env   # 仅首次配置；已有 .env 按 README 补新项，保留原配置
docker compose up -d --wait
uv run alembic upgrade head
uv run python -m app.db.seed
uv run python -m app.knowledge.build
# 当前宠物知识库不运行旧历史挖掘，避免演示问答重新入库
uv run uvicorn app.main:app --reload --port 8000
uv run pytest -q
```

只运行一个应用进程，避免多个进程写同一个 `CHECKPOINT_PATH` 文件。聊天页为 `http://127.0.0.1:8000/`，另有 `/kb` 录入页和 `/rag-eval` 评估页。已有环境的升级步骤见 [README](README.md#从第六章升级)。

## 技术栈

Python 3.12（项目环境）、FastAPI、LangChain、LangGraph、SQLite 检查点、SQLAlchemy、Alembic、MySQL 和 Milvus。依赖版本以 `pyproject.toml`、`uv.lock` 和 `compose.yaml` 为准。模型走 OpenAI 兼容协议，配置集中在 `app/config.py`；同名环境变量优先于 `.env`。

## 目录与约定

- `app/agent/` 持有唯一聊天图；`app/api/`、`app/services/`、`app/repositories/`、`app/tools/`、`app/db/` 分别处理接口、服务、读写、工具和数据库。
- 模型只在 `app/model.py` 构造；`app/routes.py` 保留兼容路由和测试依赖导出，聊天运行时通过 `get_agent_runtime_dep` 注入。
- `app/knowledge/` 管知识库，`app/rag_eval/` 管隔离评估。两者共用检索；评估生成与聊天图生成的区别见 [README](README.md#怎样读生成指标)。
- `app/web/` 由 `app.frontend()` 同源托管，保持零构建，不额外引入 Node 或前端框架。离线测试使用假模型、临时 SQLite 和内存向量库。
- 知识块原文以 MySQL 为准，Milvus 保存可重建的检索副本；SQLite 检查点只保存运行时会话状态。
- `create_ticket` 不绑定给 Agent；只有顾客提交前端表单才建单。转人工仅在前端模拟。工具边界见 [ADR 0004](docs/adr/0004-workflow-react-agent.md)；修改分流、退款售后或暂停恢复前，读 [ADR 0005](docs/adr/0005-intent-routing-refund-flow.md)。
- 修改历史预算、摘要、消息审计或历史恢复前，读 [ADR 0006](docs/adr/0006-three-layer-context-and-summary.md)。
- 文档、代码注释和提交消息使用中文；不提交 `.env`，不把密钥写进日志和错误响应。

## 当前状态

第七章实现、自动化验收、真实摘要模型评估、真实模型端到端验收和本机服务检查见 [第七章开发记录](dev-notes/ch07.md)；外部 Jev 在验收中出现过一次偶发超时，按设计进入“其他”兜底。第六章历史评估见 [第六章开发记录](dev-notes/ch06.md)，任务状态以 GitHub issue 为准。

维护知识库前，读 [六份知识文档与恢复](README.md#六份知识文档与恢复)，保留备份和旧集合；旧演示历史保持离线，不参与当前宠物知识库的挖掘。

RAG 评估前，读 [评估运行说明](README.md#rag-检索与生成质量评估) 和 [pet300 标注](evaluations/pet300/README.md)；分流、指代或扩写评估前，读 [意图评估说明](evaluations/intents/README.md)。真实模型评估需用户授权；知识、标注、模型、阈值或相关实现变化后新建运行，旧报告和快照保持原样。RAG 页面保持报告和个案台账，不增加全部题目的逐题明细。

## Agent skills

### Issue tracker

新需求、计划和任务使用 GitHub Issues 管理。创建、读取或更新任务前，阅读 [任务跟踪规则](docs/agents/issue-tracker.md)。

### Triage labels

分类任务时使用五个默认分类，见 [分类词汇表](docs/agents/triage-labels.md)。

### Domain docs

本仓库采用单上下文布局。探索业务代码、编写 spec 或设计变更前，按 [领域文档规则](docs/agents/domain.md) 读取术语表和相关 ADR。
