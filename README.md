<p align="center">
  <img src="app/web/favicon.svg" width="72" height="72" alt="MewHelp 小猫图标">
</p>

# MewHelp AI 智能客服

面向电商售后的智能客服工程示例：查订单、查政策、回答有依据的内容，并在需要时让顾客确认订单或提交工单。未解决的问题经过人工审核后，可以补成新的知识。

[快速开始](#快速开始) · [功能](#能做什么) · [工作方式](#工作方式) · [开发与测试](#开发与测试) · [详细文档](#详细文档)

> [!NOTE]
> 项目用于本机或可信内网演示，没有登录鉴权和限流。订单、商品、物流与保修查询使用演示数据；退款表单创建待处理工单，转人工为前端模拟。

## 能做什么

- **有出处的回答**：先检索知识，再检查证据；支持完整回答、回答有依据的部分并追问，以及知识不足时拒答。正文在模型生成过程中按帧显示，提示词要求知识事实使用本轮引用编号，点击引用可查看来源原文。
- **售后办理与顾客确认**：退款、换货等诉求先查订单和政策。缺订单号或订单不属于当前顾客时显示订单卡；建工单前展示预览，顾客确认后才执行。
- **动态工具接入**：内置工具自动登记，独立 MCP 工具服务提供物流、保修和退货进度查询。工具定义直接提供给模型，新增工具无需维护提示词名单。
- **长会话上下文**：近期对话保留原文，较早对话压缩，更早内容形成会话摘要；检查点支持应用重启后继续对话。
- **知识改进闭环**：汇集证据不足或顾客反馈未解决的问题，查重归并、人工审核，核准后发布到知识库。
- **观测与质量评估**：可接自部署 Langfuse 查看调用链路；独立评估页比较检索策略、回答质量和人工确认的编造个案。

## 快速开始

### 1. 准备环境

需要 [uv](https://docs.astral.sh/uv/)、Python 3.12 和带 Compose 的 Docker。聊天与知识检索需要真实模型服务：

| 服务 | 用途 | 配置 |
| --- | --- | --- |
| 聊天模型 | 回答、意图分类、指代消解与摘要；指代消解固定关闭思考 | `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` |
| 嵌入与重排 | 把文本转成检索向量，并重排候选知识 | `EMBEDDING_API_KEY`；示例使用硅基流动 |
| MySQL 与 Milvus | 保存业务数据、知识原文和检索副本 | 使用仓库提供的 `compose.yaml` |

```bash
git clone https://github.com/yycy134679/MewHelp-ai-customer-service.git
cd MewHelp-ai-customer-service
uv sync --python 3.12
cp .env.example .env
```

已有 `.env` 时保留原文件。编辑 `.env`，填写上表的模型配置；`DATABASE_URL` 默认与 Compose 中的数据库一致。

`.env.example` 默认使用 `INTENT_BACKEND=chat`，意图分类复用聊天模型，不需要额外的 OpenRouter 密钥。需要 Jev 的独立分类或范围判断时，按[运行指南](docs/运行指南.md#jev-分类与服务范围判断)填写 `JEV_*`。

思考强度作用于主力 Agent、意图聊天分类、查询扩写和后台摘要；指代消解固定关闭思考。关闭参数和结构化输出方式都需与模型服务能力匹配。程序无法识别上下文窗口时，还需填写 `MODEL_CONTEXT_WINDOW`。配置说明见 [模型接入](docs/运行指南.md#接入不同的模型)和[配置参考](docs/运行指南.md#配置参考)。

### 2. 初始化数据与知识

> [!IMPORTANT]
> 以下初始化步骤用于首次运行。已有环境先看[升级说明](docs/运行指南.md#已有环境升级与配置)，保留现有配置、知识集合和备份。建库会调用嵌入服务，并按完整文档目录同步知识。

```bash
docker compose up -d --wait
uv run alembic upgrade head
uv run python -m app.db.seed
uv run python -m app.knowledge.build --docs knowledge
```

`seed` 写入演示会话与工单，建库把知识文档写入 MySQL 和 Milvus。修改过 `KNOWLEDGE_DIR` 时，`--docs` 应指向同一份完整目录。旧演示历史保持离线，不运行历史挖掘命令。

### 3. 启动工具服务和客服

```bash
uv run python -m scripts.mcp_services up
uv run uvicorn app.main:app --reload --port 8000
```

只运行一个客服进程，避免多个进程写同一个 SQLite 检查点。默认 MCP 服务在 8101、8102 端口，MySQL 在 3306，Milvus 在 19530；端口占用和服务状态排查见[常见问题](#常见问题)。

打开 [聊天页](http://127.0.0.1:8000/)，可先试“订单 1001 的物流到哪了？”。健康检查：

```bash
curl --fail -sS --max-time 5 http://127.0.0.1:8000/health
```

返回 `{"status":"ok"}` 表示应用可响应；容器状态另用 `docker compose ps` 查看。

## 使用入口

| 页面 | 地址 | 可以做什么 |
| --- | --- | --- |
| 聊天 | [首页](http://127.0.0.1:8000/) | 提问、查看引用、选择订单、确认工单与反馈 |
| 后台导航 | [/admin](http://127.0.0.1:8000/admin) | 进入知识、审核、观测和评估页面 |
| 知识库 | [/kb](http://127.0.0.1:8000/kb) | 上传或手工录入知识、预览切块、补齐向量与检索自测 |
| 缺口审核 | [/review](http://127.0.0.1:8000/review) | 查看问题证据，编辑核准答案、发布或驳回 |
| 链路与用量 | [/observability](http://127.0.0.1:8000/observability) | 查看意图用量、评估趋势和作业入口 |
| 质量评估 | [/rag-eval](http://127.0.0.1:8000/rag-eval) | 运行检索与生成评估，审阅编造个案 |
| 接口文档 | [/docs](http://127.0.0.1:8000/docs) | 查看并调试 API |

**查政策**：问“换货流程怎么走？”，正文会在模型生成过程中逐步出现，完成后可查看回答中的引用。知识只支持部分内容时，客服先说明已知内容，再追问缺少的信息。

**申请退款**：发送“我要退款”，选择对应订单。默认开启的证据自评确认资格后，Agent 才可建议退款表单；订单号自动填写，退款原因必选，补充说明选填。

**建工单**：明确要求建工单，核对类型与描述后确认提交。只有工具返回真实工单号，才表示建单成功。

**补充知识**：在 `/kb` 保存材料后，点“补齐待向量化”；未解决问题则在 `/review` 编辑核准答案后发布。示例答案不会自动变成正式知识。

## 工作方式

一张 LangGraph 图负责九类意图与五个出口。Agent 使用 ReAct 循环：先决定是否调用工具，再读结果继续查询或回答。执行器负责参数、权限、超时和审计。

```mermaid
flowchart TB
    U[顾客消息] --> C[指代消解与意图分流]
    C -->|商品咨询| K[强制检索知识]
    C -->|退款退货或售后| R[取订单与检索政策]
    C -->|物流、订单或人工| A[ReAct Agent]
    C -->|投诉、闲聊或其他| T[固定回复]
    K --> G[生成前证据检查与来源公布]
    R --> G
    G -->|完整或部分可答| A
    G -->|依据不足或检查故障| F[兜底]
    A --> S["生成中发送正文（业务来源在后续正文前公布）"]
    T --> S
    F --> S
    S --> P[末尾动作投影]
```

证据自评只判断本轮知识与订单事实是否充分；工具从注册中心动态发现，Agent 根据绑定的定义自行选择。正文随模型生成按帧显示，工具回合前言也进入正文；分类 JSON、工具参数和 reasoning 内容不进入。程序不在生成后校验引用或改写正文，来源在首个使用它的正文前公布，动作在全部正文与消息审计之后投影。知识缺失进入问题池，仅需顾客确认时不自动入池；检查故障单独记录。

| 存储 | 保存的内容 |
| --- | --- |
| MySQL | 会话消息、工单、知识块原文、轮次证据、问题池与审核记录 |
| Milvus | 可重建的语义向量与关键词检索副本 |
| SQLite 检查点 | 跨轮对话与暂停恢复的运行时状态 |

后端使用 FastAPI、LangChain、LangGraph、SQLAlchemy 和 Alembic；前端使用原生 HTML/CSS/JavaScript，由 FastAPI 同源托管，无需前端构建。依赖版本以 [pyproject.toml](pyproject.toml)、[uv.lock](uv.lock) 和 [compose.yaml](compose.yaml) 为准。

## 知识、工具与观测

**知识维护**：当前使用原项目的六份宠物商品知识和 52 个知识块；迁移前的退款表单说明和其他知识保存在备份中。MySQL 保存知识原文，Milvus 保存检索副本。来源、差异和恢复方法见[原项目数据迁移](docs/原项目数据迁移.md)。

**扩展工具**：内置模块提供 `register(registry)` 后重启客服即可登记；运行时注册的工具下次决策可用。MCP 工具在绑定和执行前重新发现，新增工具只需重启对应工具服务。未知来源默认拒绝，权限按本地配置管理。详见[工具与 MCP](docs/运行指南.md#工具与-mcp)。

**数据飞轮**：未解决问题先进入问题池，批处理归并后交人工审核，发布完成后才可检索。Langfuse 独立启停，未配置时不影响聊天。初始化观测服务和定时作业见[观测与数据飞轮](docs/运行指南.md#观测与数据飞轮)。

**质量评估**：RAG 是“先检索依据，再生成回答”的流程。评估页默认使用原项目的 300 题，比较四种检索策略，并对混合重排的证据回答评分；它不运行完整聊天图。指标含义和续跑条件见[评估与验收](docs/评估与验收.md#rag-检索与生成质量评估)。

拒答评测 v4 接受明确说明所问事项未知的回答，同时逐条检查事实依据。2026-10-29 对原答案复评，应拒答题为 60/60；全量完成 298/300，仍有两题裁判校验失败。分数变化来自评测口径和重新判分，见[真实复评记录](dev-notes/rag-generation-quality.md#拒答判据-v4-与真实复评2026-10-29)。

## 开发与测试

离线测试使用假模型、临时 SQLite 和内存向量库。无需 Docker 或真实模型密钥；MCP 集成测试会启动本机子进程并访问回环 HTTP。

```bash
uv run pytest -q
uv run python -m compileall -q app scripts evaluations
git diff --check
```

浏览器测试使用 Node.js、Playwright 与 Chrome。安装方法、真实模型验收脚本及评估命令见[评估与验收](docs/评估与验收.md)。推送 `main` 或提交 PR 时，[GitHub Actions](https://github.com/yycy134679/MewHelp-ai-customer-service/actions) 会运行离线自动检查。

2026-10-28 的证据检查改造通过 647 项离线测试，以及退款选单、商品不一致换码两条真实复测，见[验收记录](dev-notes/evidence-check.md)。真实模型评估需先获得授权；知识、标注、模型或相关实现变化后新建运行，保留历史报告与快照。

2026-10-30 的多轮对话与退款售后改造记录见[多轮对话与售后体验](dev-notes/dialogue-experience.md)。离线测试当前收集 819 项并全部通过；修复后的七组真实对话复测全部通过，见[复测报告](data/dialogue-acceptance/20261030-232753/report.md)；第二批七组场景与覆盖矩阵见[高频场景覆盖](evaluations/dialogue/coverage-7.md)，2026-10-31 的真实模型验收七组全部通过，见[第二批报告](data/dialogue-acceptance/20261031-005603/report.md)；较早的真实模型检查仍记录了检索和动作一致性方面的遗留问题。正文发送改造的离线验证与真实流式验收结果见[开发记录](dev-notes/streaming-answer-delivery.md)。

## 项目结构

```text
app/
  agent/          唯一聊天图、意图分流、ReAct Agent 与运行时
  api/            API 路由与依赖
  services/       对话上下文、摘要、售后提取与事件
  repositories/   会话、知识、工单与工具审计读写
  knowledge/      知识切分、检索、建库与向量化
  flywheel/       问题收集、归并、审核发布与观测
  rag_eval/       隔离评估引擎、报告与个案台账
  tools/          工具注册、MCP 发现、执行与权限
  db/             数据模型、连接与演示数据
  web/            聊天页和后台页面，零构建
mcp_servers/      独立物流与售后工具服务
knowledge/        知识文档与历史对话导出
migrations/       Alembic 数据库迁移
evaluations/      标注、样例与评估说明
scripts/          验收、评估、观测与服务管理
tests/            离线测试与浏览器场景
docs/             操作指南、产品设计与架构决策
dev-notes/        开发与验收记录
```

## 常见问题

**提示缺少 `JEV_API_KEY`？** 在 `.env` 设置 `INTENT_BACKEND=chat`，或为 `jev` / `jev_scope` 配置独立 Jev 密钥。系统环境变量优先于 `.env`，修改后重启客服。

**自定义模型启动时报上下文窗口错误？** 填写该服务公布的 `MODEL_CONTEXT_WINDOW`。指代消解固定关闭思考；上游响应仍慢导致选单前超时时，可调整 `COREFERENCE_TIMEOUT_SECONDS`；本机 Qwen3.8-Flash 的配置取舍见 [ADR 0009](docs/adr/0009-qwen-flash-reasoning-and-tool-boundaries.md)。

**新知识查不到？** 确认材料已保存并完成向量化。用 `/kb` 检索自测查看候选与分数；重建时 `--docs` 必须指向完整知识目录，维护前先看[备份与恢复](docs/运行指南.md#六份知识文档与恢复)。

**物流或保修工具不可用？** 执行 `uv run python -m scripts.mcp_services status`；需要时启动对应服务。日志在 `log/`，工具发现和执行的超时由 `MCP_TOOL_TIMEOUT_SECONDS` 配置。

**端口被占用？** 用 `docker compose ps` 和 MCP 状态命令确认已有服务。已有客服进程继续使用，不要再启动一个写同一检查点文件的进程。

## 详细文档

| 想了解什么 | 文档 |
| --- | --- |
| 升级、完整配置、知识维护、MCP 与 Langfuse | [运行指南](docs/运行指南.md) |
| 流式聊天、订单恢复、工单确认与数据表 | [API 参考](docs/API参考.md) |
| 离线测试、浏览器、检索与生成评估 | [评估与验收](docs/评估与验收.md) |
| 业务用词与当前规则 | [领域术语](GLOSSARY.md)、[Agent 工程规则](AGENTS.md) |
| 产品长期目标 | [产品设计](docs/产品设计.md) |
| 动态工具与顾客确认 | [ADR 0007](docs/adr/0007-dynamic-tools-and-ticket-confirmation.md) |
| 问题池、轮次证据与知识发布 | [ADR 0008](docs/adr/0008-observability-and-flywheel.md) |
| 模型思考配置与动态工具边界 | [ADR 0009](docs/adr/0009-qwen-flash-reasoning-and-tool-boundaries.md) |
| 生成中发送正文与删除生成后检查 | [ADR 0010](docs/adr/0010-streaming-answer-delivery.md) |

历史章节与验收入口见[历史文档索引](docs/运行指南.md#历史文档索引)，任务状态以 [GitHub Issues](https://github.com/yycy134679/MewHelp-ai-customer-service/issues) 为准。
