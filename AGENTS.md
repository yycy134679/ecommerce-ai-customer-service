# 项目工程规则

## 项目定位

MewHelp 是面向电商售后的智能客服。唯一 LangGraph 图负责九类意图、三层上下文与顾客确认；第九章接入自部署 Langfuse，把未解决问题接成收集、查重、人工审核和知识发布闭环。使用方式、接口和配置见 [README](README.md)，长期目标见 [产品设计](docs/产品设计.md)。

## 运行

```bash
uv sync
cp .env.example .env   # 仅首次配置；已有 .env 按运行指南补新项，保留原配置
docker compose up -d --wait
uv run alembic upgrade head
uv run python -m app.db.seed
uv run python -m app.knowledge.build
uv run python -m scripts.mcp_services up
# 当前宠物知识库不运行旧历史挖掘，避免演示问答重新入库
uv run uvicorn app.main:app --reload --port 8000
uv run pytest -q
```

只运行一个应用进程，避免多个进程写同一个 `CHECKPOINT_PATH` 文件。聊天页为 `http://127.0.0.1:8000/`；后台从 `/admin` 进入，另有 `/kb`、`/review`、`/observability` 和 `/rag-eval`。已有环境升级见 [运行指南](docs/运行指南.md#从第八章升级)，Langfuse 独立启停见 [第九章运行说明](docs/运行指南.md#观测与数据飞轮)。

## 使用的技术

Python 3.12（项目环境）、FastAPI、LangChain、LangGraph、MCP Python SDK、LangChain MCP Adapters、SQLite 检查点、SQLAlchemy、Alembic、MySQL 和 Milvus。依赖版本以 `pyproject.toml`、`uv.lock` 和 `compose.yaml` 为准。模型走 OpenAI 兼容协议，配置集中在 `app/config.py`；同名环境变量优先于 `.env`。

## 目录与约定

- `app/agent/` 持有唯一聊天图；`app/api/`、`app/services/`、`app/repositories/`、`app/tools/`、`app/db/` 分别处理接口、服务、读写、工具和数据库。
- 模型只在 `app/model.py` 构造；`app/routes.py` 保留兼容路由和测试依赖导出，聊天运行时通过 `get_agent_runtime_dep` 注入。
- `app/knowledge/` 管知识库，`app/rag_eval/` 管隔离评估。两者共用检索；评估生成与聊天图生成的区别见 [评估与验收](docs/评估与验收.md#怎样读生成指标)。
- `app/flywheel/` 管轮次证据、反馈、审核、观测和白名单作业；修改证据闸、反馈身份、查重或知识发布前，读 [ADR 0008](docs/adr/0008-observability-and-flywheel.md)。
- `app/web/` 由 `app.frontend()` 同源托管，保持零构建，不额外引入 Node 或前端框架。离线测试使用假模型、临时 SQLite 和内存向量库；MCP 集成测试使用本机子进程和回环 HTTP。
- 知识块原文以 MySQL 为准，Milvus 保存可重建的检索副本；SQLite 检查点只保存运行时会话状态。
- `create_ticket` 只有顾客明确要求且前端确认才执行；原投诉与退款表单保留。转人工仅在前端模拟。修改工具注册、MCP、权限、工具审计或建单确认前，读 [ADR 0007](docs/adr/0007-dynamic-tools-and-ticket-confirmation.md)；修改退款售后或订单选择器前，读 [ADR 0005](docs/adr/0005-intent-routing-refund-flow.md)。
- 工具由注册中心动态发现，经出口权限筛选后通过 `bind_tools` 传递定义；新增工具不需要修改提示词或证据自评结构。提示词按业务规则引用现有工具名，但不作为绑定白名单。修改证据自评或模型思考配置前，读 [ADR 0009](docs/adr/0009-qwen-flash-reasoning-and-tool-boundaries.md)。
- 修改历史预算、摘要、消息审计或历史恢复前，读 [ADR 0006](docs/adr/0006-three-layer-context-and-summary.md)。
- 文档、代码注释和提交消息使用中文；不提交 `.env`，不把密钥写进日志和错误响应。

## 当前状态

第九章已完成本机自动化、真实飞轮闭环及两轮 pet300 验收，见 [开发与验收记录](dev-notes/ch09.md)；[Issue #30](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/30) 已关闭。定时任务需按[运行指南](docs/运行指南.md#生成报表与定期运行)配置，不会自动安装。

证据自评与部分回答改造已通过退款、换码真实复测及离线测试，工具保持动态发现与绑定，见 [Issue #35 验收记录](dev-notes/evidence-check.md)。

多轮对话与退款售后体验的记录见 [Issue #38 记录](dev-notes/dialogue-experience.md)。2026-10-30 的全量离线运行收集 815 项并全部通过，第二批七组测试集补充后当前收集 819 项；修复后的七组真实对话复测全部通过，见[复测报告](data/dialogue-acceptance/20261030-232753/report.md)；第二批场景与覆盖矩阵见[高频场景覆盖](evaluations/dialogue/coverage-7.md)，2026-10-31 的真实模型验收七组全部通过，见[第二批报告](data/dialogue-acceptance/20261031-005603/report.md)；较早的真实模型检查仍记录了检索和动作一致性方面的遗留问题；修改相关内容时先核对这份记录。回答在模型生成过程中发送，正文包含工具回合前言，程序不在生成后校验引用、改写退款正文或核对售后事实；真实流式验收与时间记录见 [正文发送记录](dev-notes/streaming-answer-delivery.md)；修改正文发送、来源公布或暂停恢复前，读 [ADR 0010](docs/adr/0010-streaming-answer-delivery.md)。

三层上下文历史验收见 [第七章开发记录](dev-notes/ch07.md)，第六章历史评估见 [开发记录](dev-notes/ch06.md)；任务状态以 GitHub issue 为准。

维护知识库前，读 [六份知识文档与恢复](docs/运行指南.md#六份知识文档与恢复)，保留备份和旧集合；旧演示历史保持离线，不参与当前宠物知识库的挖掘。

RAG 评估前，读 [评估运行说明](docs/评估与验收.md#rag-检索与生成质量评估) 和[原项目 300 题](evaluations/original/eval_ch04.jsonl)；分流、指代或扩写评估前，读 [意图评估说明](evaluations/intents/README.md)。真实模型评估需用户授权；知识、标注、模型、阈值或相关实现变化后新建运行，旧报告和快照保持原样。RAG 页面保持报告和个案台账，不增加全部题目的逐题明细。

## Agent skills

### Issue tracker

新需求、计划和任务使用 GitHub Issues 管理。创建、读取或更新任务前，阅读 [任务跟踪规则](docs/agents/issue-tracker.md)。

### Triage labels

分类任务时使用五个默认分类，见 [分类词汇表](docs/agents/triage-labels.md)。

### Domain docs

本仓库采用单上下文布局。探索业务代码、编写 spec 或设计变更前，按 [领域文档规则](docs/agents/domain.md) 读取术语表和相关 ADR。
