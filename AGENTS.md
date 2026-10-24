# 项目工程规则

## 项目定位

MewHelp 是面向电商售后场景的智能客服。当前实现到第五章“确定性 Workflow + ReAct Agent”：聊天入口按七类意图分到四个出口，知识问题强制检索并过生成前证据闸，订单和物流等业务问题由最多 6 次模型决策的 Agent 组合现有工具；投诉和闲聊使用固定回复。会话状态由 AsyncSqliteSaver 写入本地检查点，成功轮的消息、工具调用和结果写入 MySQL。客服仍复用查订单、商品、物流、常见问题和工单能力，只有顾客在前端提交表单才建单；转人工是前端模拟。知识检索在 Milvus 上融合 dense 与原生 BM25，经 BGE 重排后产生可点击引用；弱证据写 MySQL 低置信度问题池。知识文档一条命令建库，人工客服历史对话可分批挖掘问答对。本机另提供 `/kb` 知识库录入页和 `/rag-eval` 评估页。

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

第五章新增 `CHECKPOINT_PATH`（默认 `data/langgraph-checkpoints.sqlite`）和 `AGENT_MAX_STEPS`（默认 6）。本机只运行一个应用进程，不能让多个进程同时写同一个检查点文件。

浏览器对话页：`http://127.0.0.1:8000/`。知识库录入页：`http://127.0.0.1:8000/kb`。四策略评估页：`http://localhost:8000/rag-eval`。

## 技术栈

Python 3.12（项目环境）、FastAPI、LangChain（langchain-core、langchain-openai）、LangGraph、langgraph-checkpoint-sqlite、SQLAlchemy、Alembic、MySQL 8.4（Docker）、Milvus 2.6（Docker，pymilvus）、python-multipart、OpenAI 兼容嵌入接口、pydantic-settings、uv、pytest。聊天模型与嵌入模型都走 OpenAI 兼容协议，配置集中在 `app/config.py`，本地用 `.env`，同名环境变量优先。

## 目录与约定

- `app/`：分层应用代码；模型构造的唯一入口是 `app/model.py`，测试接缝由 `app/routes.py` 导出：`get_model_dep`、`get_database_dep`、`get_tool_registry_dep`、`get_knowledge_dep`、`get_material_store_dep`、`get_vector_tasks_dep`。
- `app/agent/`：唯一的 LangGraph 对话图、状态、确定性 Workflow 节点、ReAct Agent、SQLite 检查点和运行时会话锁。
- `app/api/`、`app/services/`、`app/repositories/`、`app/tools/`、`app/db/`：接口、编排、读写、工具、数据库五层。
- `app/knowledge/`：文档切分、双写建库、向量化、混合检索、查询理解、重排、证据回答、四策略评估、历史对话挖掘与材料文件管理；向量库接口有 Milvus 实现和内存实现，自动化测试不连 Milvus。
- `app/rag_eval/`：CLI 与页面共用的隔离评估引擎、任务恢复、指标和结果持久化。
- `app/web/`：零构建聊天页、`/rag-eval` 评估页和 `/kb` 录入页，由 `app.frontend()` 同源托管；不额外引入 Node 或前端框架。
- `tests/`：不联网的自动化测试，用假模型替换真实上游。
- `docs/`：产品设计与工程技能配置；`docs/adr/`：架构决策记录；`GLOSSARY.md`：领域术语表。
- `.scratch/ch01/`、`.scratch/ch01-web/`、`.scratch/ch02/`、`.scratch/ch03/`、`.scratch/ch04/`：各章 spec、计划和任务卡；`.scratch/ch05-acceptance/`：第五章离线和浏览器验收证据；`dev-notes/ch01.md` 至 `dev-notes/ch05.md`：开发与验收记录。
- `.scratch/kb-entry/`：知识库录入页 spec、计划、任务卡和验收证据；`dev-notes/kb-entry.md`：开发与真实验收记录。
- `knowledge/`：知识文档与历史对话导出；`evaluations/pet300/`：当前原始评估集、章节映射、评分要点与冲突依据；`evaluations/intents/`：七类意图标注集；`scripts/`：裸 ReAct 演示、意图评估和五场景验收；`migrations/`：Alembic 迁移；`compose.yaml`：本地 MySQL 与 Milvus。
- 文档、代码注释和提交消息使用中文；不提交 `.env`，不把密钥写进日志和错误响应。

## 当前状态

第五章（确定性 Workflow + ReAct Agent）已在 2026-10-24 完成代码实现与离线验收。唯一聊天入口仍是 `POST /chat/stream`，由 `app/agent/graph.py` 的同一条编译图处理七类意图；知识类先强制检索并过证据闸，业务数据类进入最多 6 步的 ReAct Agent，投诉和闲聊使用固定回复。`AsyncSqliteSaver` 把会话状态写到 `CHECKPOINT_PATH`，成功轮审计写 MySQL，失败轮删除检查点。离线 354 个测试通过，五场景脚本 5/5 通过，两个浏览器测试通过；证据见 [第五章开发记录](dev-notes/ch05.md) 和 [`.scratch/ch05-acceptance/`](.scratch/ch05-acceptance/)。

真实模型、真实 Milvus 检索和真实 MySQL 业务链路未获授权，第五章交付未执行这些验证，不能把离线假模型结果写成真实验收。当前不关闭 #17，也不改动 #10–#16 的状态。

当前工具：`query_order(order_id)` 返回可空的 `tracking_no`，`query_logistics(tracking_no)` 只接物流单号，`query_product(product_id)`、`query_faq(keyword, category)` 继续复用；`suggest_actions` 只写动作建议，`create_ticket` 不绑定给 Agent，建单只走 `POST /api/actions/create-ticket`。投诉的两个动作是前端按钮，转人工只在页面本地模拟，不改后端会话状态。详细契约见 [README](README.md) 和 [ADR 0004](docs/adr/0004-workflow-react-agent.md)。

第四章（混合检索、重排与评估）已在 2026-10-23 完成代码实现验收。`/rag-eval` 已改成报告页：概况与结论卡、MRR / Recall@5 / 证据覆盖三张分桶图、端到端答案覆盖图、编造个案台账；按用户要求不提供逐题明细。评估拆成检索段和生成段，检索段 1200/1200 已完成；整库生成运行 `9b65f8dc054241929016229354ac0bf5` 完成 297/300（3 题裁判格式失败），更早的 `b22f34d086804a0cbb19fefc7d2f5a45` 仍停在生成 72/1200，结果和快照不改。生成提示词已补范围词、总起句和自查项约束，9 题定向复测 0 标记（`683c147cf0cd4312b2aaff2a18ef7faa`）；继续调用生成与裁判模型需用户授权。已有报告、引用与反馈截图、低置信度入池证据见 [第四章开发记录](dev-notes/ch04.md)。当前使用方式见 [README](README.md)，长期目标见 [产品设计](docs/产品设计.md)。

生产知识库已替换为六份宠物商品文档，集合为 `knowledge_pet_20261023_083455_ba90fe`，共 52 块。旧文件与数据可恢复，恢复入口见 README；不要运行旧历史挖掘导出，以免演示问答重新入库。语义与 BM25 的分数口径不同，RRF 分数只表示排名；在线证据置信度以重排分数和生成阶段证据判断为准。

当前评估标注为 `pet300-v2`，33 题的 37 条问题已修正；原题与 v1 标注保留，旧报告不重算。修正依据、在线知识同步及恢复见 [冲突修正记录](dev-notes/pet300-conflicts.md)。此前实现与运行状态见 [知识替换与评估页记录](dev-notes/rag-eval.md)。评估运行持有知识与配置快照；改动实现、模型、阈值或标注后新建运行，禁止改旧运行快照来绕过续跑校验。

第三章、知识库录入页和此前章节记录保留各章当时的实现与验收结果。

## Agent skills

### Issue tracker

新需求、计划和任务使用 GitHub Issues 管理。创建、读取或更新任务前，阅读 [任务跟踪规则](docs/agents/issue-tracker.md)。

### Triage labels

分类任务时使用五个默认分类，见 [分类词汇表](docs/agents/triage-labels.md)。

### Domain docs

本仓库采用单上下文布局。探索业务代码、编写 spec 或设计变更前，按 [领域文档规则](docs/agents/domain.md) 读取术语表和相关 ADR。
