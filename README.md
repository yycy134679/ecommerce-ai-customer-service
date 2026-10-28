# MewHelp AI 智能客服

面向电商售后场景的智能客服。唯一的 LangGraph 图分流九类意图，用三层上下文保留长会话，查订单和政策后再处理售后。第九章增加自部署 Langfuse 链路观测、按意图统计 token 用量，以及未解决问题从收集到人工审核、发布知识的闭环。

完整的长期产品设计见 [产品设计](docs/产品设计.md)。

## 当前实现与验收

2026-10-28 完成证据检查与部分回答改造：信息不完整时回答有依据的内容并追问，区分知识缺失、待顾客确认和检查故障。工具保持注册中心动态发现与绑定；本机验收使用 Qwen3.8-Flash `medium`。退款、换码真实复测及 647 项离线测试通过，见 [Issue #35 验收记录](dev-notes/evidence-check.md)和 [ADR 0009](docs/adr/0009-qwen-flash-reasoning-and-tool-boundaries.md)。

第九章原始本机验收：自动化测试 588 项通过，真实模型跑通问题收集、审核发布、再次回答和旧轮反馈；置信度校准与两轮 pet300 完整评估已完成。结果见 [第九章开发与验收记录](dev-notes/ch09.md)，需求见 [Issue #30](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/30)，部署与使用见 [第九章运行说明](#第九章观测与数据飞轮)。

2026-10-27 补齐业务数据路径的常见问题引用：全套离线测试 610 项及来源浮层浏览器测试通过，见 [引用修复与验收](dev-notes/faq-citations.md)。

第八章动态工具、MCP 和工单确认的历史实现见 [开发记录](dev-notes/ch08.md)及[真实验收](dev-notes/ch08-live-20261026.md)。

第七章实现、自动化测试、真实摘要模型评估和真实模型端到端验收见 [第七章开发记录](dev-notes/ch07.md)。第六章实现、离线测试、浏览器验收和真实模型评估见 [第六章开发记录](dev-notes/ch06.md)。第五章的历史验收保留在 [第五章开发记录](dev-notes/ch05.md)。

## 一轮对话怎样走

系统先结合会话摘要和近期对话补全“它”“这单”等指代，再返回九类意图和置信度。五个出口由代码固定；程序会保留待补齐的明确建单请求，服务范围明确拒绝时仍优先拦截：

- **知识类**：商品咨询强制检索，先检查问题范围，再过证据闸和生成前充分性自评。混合重排默认使用评估集校准的四信号置信度，其他策略沿用各自分数口径。
- **业务数据类**：物流、订单和人工诉求交给多步 Agent，按需查订单、商品、物流或常见问题。查物流必须先取得 `query_order` 返回的 `tracking_no`。
- **退款售后**：退款退货和售后先取订单，再扩写三条政策查询，与完整问题一起召回、去重并重排。证据充分后，Agent 依据订单和政策回答；一般政策问题跳过取单。这个出口不重复做超范围判断。
- **投诉**：固定安抚话术加“转人工”“建工单”按钮。
- **固定话术**：闲聊引回售后服务；“其他”请顾客说具体些。分类失败、超时或无效输出也归“其他”，不执行业务查询。

意图置信度只记录，不按阈值改判；它与证据闸的 `evidence_confidence` 是两项判断。Agent 默认最多做 6 次模型决策，由 `AGENT_MAX_STEPS` 调整。每轮成功审计后，运行时会检查历史预算：层 1 超限时把较早消息降为层 2；层 2 超限时在后台逐段生成梗概。Trace 记录原话、`resolved_query`、意图、置信度、出口、扩写查询、取单方式和失败原因。审计与低置信度问题池保存顾客原话。

## 第八章工具与建单

内置工具在启动时自动扫描登记。新增工具模块只需定义工具并提供 `register(registry)`，不用修改核心名单；新增文件后重启客服服务。运行时调用注册中心的 `register` 后，下次模型决策即可使用新工具。示例为优惠查询工具。

两个 MCP Server 使用官方 Python SDK，通过 Streamable HTTP 独立提供物流、在保与退货进度查询。启动和升级步骤见[快速开始](#快速开始)及[从第七章升级](#从第七章升级)。客服用 `MultiServerMCPClient` 在模型绑定和工具执行前重新发现工具，不缓存清单。新工具只需重启对应 MCP Server，客服服务无需重启。内置物流工具已退出生产注册。

工具名称、用途和参数通过 `bind_tools` 提供给模型，Agent 自行选择调用。新增 MCP 工具沿用注册中心和权限规则，提示词与证据自评结构不维护工具名单。

```bash
uv run python -m scripts.mcp_services status
# 只重启物流 Server；客服服务继续运行
uv run python -m scripts.mcp_services down logistics
uv run python -m scripts.mcp_services up logistics
# 停止两个 MCP Server
uv run python -m scripts.mcp_services down
```

物流与售后默认地址分别为 `http://127.0.0.1:8101/mcp`、`http://127.0.0.1:8102/mcp`。用 `MCP_LOGISTICS_URL`、`MCP_AFTERSALES_URL` 覆盖，留空可关闭来源。Server 日志与进程标识保存在 `log/`。单个 Server 不可用时告警并跳过，其余工具继续服务。

工具统一按 JSON Schema 校验。错误参数、权限拒绝、查询落空和系统故障如实回灌模型。两个自建 MCP 来源由本地规则允许 query_ 前缀查询；外部声明不能授予写权限。新增其他来源先配置本地权限。结果 JSON 保留中文，物流内部状态码在客服侧翻译。

“人工”意图包含明确建工单、转人工或人工跟进的请求，分类本身不转接或建单。

在聊天输入“帮我建个工单”，客服应先追问具体问题。补充后出现工单预览；点“确认提交”才写入 `tickets`，回复包含工单号；点“取消”不建单。预览期间改发消息会取消旧确认。刷新页面后不恢复预览卡。投诉按钮建单和退款表单保持原用法。

`tool_audit_logs` 独立记录调用参数、来源、结果摘要、状态、重试次数与耗时。校验拦截与权限拒绝同样记录；审计写失败不阻断业务。会话字段沿用当前字符串主键，无外键。耗时只计实际校验与执行，不包含顾客等待确认的时间。完整边界见 [ADR 0007](docs/adr/0007-dynamic-tools-and-ticket-confirmation.md)。

只读暂时性故障默认最多重试两次，写操作不自动重试。内置默认超时五秒、MCP 十秒；原知识检索超时配置继续生效。写超时需要核实实际结果，不能直接再次提交。

演示物流超时：先停止物流 Server，在独立终端执行以下命令；验收后停止该终端进程，再用管理命令恢复。

```bash
uv run python -m scripts.mcp_services down logistics
MOCK_DELAY_SECONDS=12 uv run python -m mcp_servers.logistics
```

演示写超时：用 `DEMO_TICKET_DELAY_SECONDS=6 TOOL_TIMEOUT_SECONDS=1` 启动客服服务，并在前端确认建单。审计应为“超时”，重试次数为零。演示延迟发生在写库前，可以取消；真实写入超时的结果仍须核实。正常运行保持 `DEMO_TICKET_DELAY_SECONDS=0`。

## 三层上下文与预算

token 是模型估算文本长度的单位。项目默认按约 1.2 个字符折算 1 token，用同一系数检查输入、裁剪历史和计算分层用量。

`conversations` 用两个 MySQL 消息 ID 划分历史，消息原文一直保留：

| 层 | 消息范围 | 发给模型的内容 |
| --- | --- | --- |
| 层 3 | `id <= summary_upto_msg_id` | 最近几段后台梗概，不再发送原文 |
| 层 2 | `summary_upto_msg_id < id <= layer1_from_msg_id` | 用户原话、工具调用结构和截短的客服回答；小工具结果保留，大工具结果换成一行标识 |
| 层 1 | `id > layer1_from_msg_id` | 最近对话原文 |

边界只在用户消息之前移动，所以同一轮的用户问题、工具调用和回答不会拆到两层。层 1 超预算时一次移动到位；层 2 超预算时才在回复发出后逐段生成梗概。完整决策见 [ADR 0006](docs/adr/0006-three-layer-context-and-summary.md)。

历史预算从模型窗口倒推：

```text
fixed    = SYSTEM_PROMPT_TOKENS + RERANK_TOP_K × EVIDENCE_TOKENS_PER_CHUNK
           + SUMMARY_INJECT_SEGMENTS × SUMMARY_TOKENS_PER_SEGMENT
           + MAX_OUTPUT_TOKENS + BUDGET_SAFETY_MARGIN
peak     = MAX_USER_INPUT_TOKENS + MAX_AGENT_STEPS × (TOOL_RESULT_MAX_TOKENS + AGENT_STEP_AI_TOKENS)
per_turn = MAX_USER_INPUT_TOKENS + MAX_OUTPUT_TOKENS + MAX_AGENT_STEPS × LAYER2_TOOL_KEEP_TOKENS
room     = window - fixed - peak
sliding  = min(CONTEXT_BUDGET_TURNS × per_turn, room)
层 1 预算 = sliding × LAYER1_RATIO
层 2 预算 = sliding × (1 - LAYER1_RATIO)
```

演示级联时整组使用以下配置。只缩小窗口不够，因为固定开销和单轮峰值会先把可用的 `room` 扣成 0：

```dotenv
MODEL_CONTEXT_WINDOW=18000
MAX_OUTPUT_TOKENS=2000
MAX_USER_INPUT_TOKENS=2000
MAX_AGENT_STEPS=3
TOOL_RESULT_MAX_TOKENS=1200
RERANK_TOP_K=5
```

其余取默认值，预期启动日志为 fixed `5250`、peak `7100`、滑窗 `5650`、层 1 `3954`、层 2 `1695`。默认窗口正常聊二十轮不应触发降级。实际数字以启动日志和自动化测试为准。

控制台日志同时写入 `log/app.log`。排查实际模型输入和级联时使用：

```bash
rg 'model_ctx|history_ctx' log/app.log
rg '层1 降级|summary (trigger|start|done|skipped|failed)' log/app.log
```

`model_ctx` 记录主力 Agent 每次收到的摘要、滑窗消息和 token；`history_ctx` 记录指代消解与意图分类共用的摘要和最近对话。日志不记录 API Key。

## 选订单，提交退款申请

打开聊天页，发送“我要退款”：

1. 系统在回复下显示五张演示订单卡片，包含订单号、商品、规格、状态和金额。
2. 点选订单后，系统在同一条回复下继续查政策并回答。你也可以不选订单，直接发新问题；旧卡片随即停用。
3. 政策支持退款且所需条件已确认时，回复下出现“申请退款”。订单号已经填好且不可改；退款原因必选，补充说明选填。
4. 提交成功后显示工单号。退款单等待客服处理，系统不执行真实退款。

聊天页退款表单所需的信息见 [MewHelp 退款申请](knowledge/mewhelp-refund-form.md)。已有环境更新代码后，在 `/kb` 的材料清单中为该文件点“重试入库”，再点“补齐待向量化”，让客服检索到这条知识。退款售后证据自评同时参考本轮查到的订单，但订单状态不能代替退款政策或商品状态。

顾客描述与所选商品不一致，或订单缺少判断资格的信息时，如果知识中有相关通用政策，客服可以先说明政策，再请顾客确认订单或条件。换尺码是否属于同款换货需看政策是否明确规定，未规定时联系客服确认。

默认开启的证据自评未确认退款资格，或标记所选订单待确认时，程序会移除退款表单建议，并把实际保留的动作回传模型。客服仍可说明准备材料；订单待确认时先说明通用政策并确认订单，避免无关查询。正文命中不可用退款按钮指引或系统校验检查时，先重写一次，仍不合格则兜底。关闭自评时保留原有退款入口，由 Agent 按政策和已确认条件建议表单。

订单工具仍使用已有演示商品。已签收订单缺少商品完好、拆封情况或签收日期时，客服需要说明条件或追问。

## 问政策，点引用，查原文

问“退货运费谁承担”时，不需要先选订单。系统用完整问题和三条扩写查询检索政策；商品咨询则保留单次查询理解与同义词扩展。默认检索使用 Milvus 原生 BM25 和语义向量混合召回，再统一重排。

证据闸拒绝弱证据或检索失败的问题，回复固定兜底并把原话写入低置信度问题池。过闸后的知识与政策回答至少带一个本轮 `[n]` 引用；漏引或乱引先受控重写一次，仍不合格时只发固定兜底，不显示来源和动作。

证据自评区分完整可答、部分可答和关键知识不足。完整可答进入 Agent；部分可答只使用自评选中的本轮过闸知识块，说明已知信息并追问。关键知识不足时兜底并入池，部分可答涉及知识缺失时也入池；仅需顾客确认时不自动入池，顾客反馈未解决仍可入池。自评调用或结果校验失败时提示稍后重试，记录错误类型，不作为知识缺口。

问“运费怎么算”时，即使系统把问题分到物流路径，只要查到了带来源的常见问题，回答也必须包含本轮有效引用。订单状态和物流轨迹等业务数据不要求知识引用。编号校验与重写机制见 [ADR 0004](docs/adr/0004-workflow-react-agent.md#主力-react-agent)。

点击引用可查看回答时携带的知识块原文与章节，也可打开当前原文页面。每段回答左下角可点满意或不满意；反馈提交后端，成功后显示“已反馈”，失败可重试。👎 把该轮原问题和召回快照写入问题池，👍 只记日志；浏览器仍保留本地反馈记录。刷新后可对有轮次证据的历史回答反馈，升级前没有轮次证据的旧回答不补建快照。

知识材料由 `/kb` 录入。MySQL 保存知识块原文，Milvus 保存可重建的检索副本；扩写不产生新的知识块。

## 快速开始

需要 [uv](https://docs.astral.sh/uv/) 和 Docker。

```bash
uv sync  # 安装项目依赖
cp .env.example .env  # 仅首次配置；已有 .env 时保留原文件
# 编辑 .env：填写 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL、EMBEDDING_API_KEY，
# 并确认 DATABASE_URL 与 compose 配置一致

docker compose up -d --wait
uv run alembic upgrade head
uv run python -m app.db.seed
uv run python -m app.knowledge.build
uv run python -m scripts.mcp_services up
# 当前六份文档验收不运行历史挖掘，避免旧演示问答重新入库
uv run uvicorn app.main:app --reload --port 8000
```

浏览器打开 http://127.0.0.1:8000/ 。订单和商品工具按编号查询演示数据；订单 1001 已发货，查订单会返回物流单号，查物流只接受这个物流单号。

知识库录入页在 http://127.0.0.1:8000/kb 。

会话检查点默认写到 `data/langgraph-checkpoints.sqlite`，目录不存在时自动创建。本机按单进程运行，不加 `--workers`；不要让多个进程同时写同一个检查点文件。升级后先访问 `/health`，再打开聊天页确认静态资源可加载。

### 从第八章升级

保留现有 `.env` 和知识集合，执行 `uv sync`、`uv run alembic upgrade head` 后重启唯一客服进程。迁移 `0009` 新建 `review_queue`、`eval_runs`、`turn_evidence`，并给问题池增加召回快照、归并落点和轮次标识。

按 [第九章运行说明](#第九章观测与数据飞轮)补齐 Langfuse 配置。证据置信度默认采用已校准阈值，自评默认开启；配置与回退方式见[新增配置](#新增配置)。飞轮需手动或定时批处理，原话落池后不会立即进入待审队列。

### 从第七章升级

保留已有 `.env`、知识库和检查点，运行 `uv sync`、`uv run alembic upgrade head`，再启动两个 MCP Server 并重启单进程客服。迁移 `0008` 只新增无外键的 `tool_audit_logs`；会话字段沿用现有 `VARCHAR(128)` 主键，不改旧消息与工单。

```bash
uv sync
uv run alembic upgrade head
uv run python -m scripts.mcp_services up
uv run python -m scripts.mcp_services status
uv run uvicorn app.main:app --reload --port 8000
```

现有配置缺少 `MCP_LOGISTICS_URL`、`MCP_AFTERSALES_URL` 时，分别使用本机 8101、8102 的 `/mcp`；地址留空可关闭来源。新增超时与演示项见[配置表](#新增配置)。无需重建知识库。更早版本升级时，`upgrade head` 会顺序执行中间迁移，再按各章说明补齐配置。

### 从第五章升级

保留已有 `.env` 和知识库。新增配置都有默认值，需要单独选择分类模型时再填写：

```dotenv
INTENT_MODEL=
INTENT_SMALL_MODEL=
INTENT_MODE=accuracy
INTENT_CONF_THRESHOLD=0.8
```

`INTENT_MODEL` 为空时复用聊天模型，非空时沿用 `LLM_*` 的服务地址和密钥；在 `chat` 模式用于主判，在 `jev_scope` 模式用于复判。后三项是成本降级预留配置；目前 `cost` 模式会在启动时报错，阈值不参与分类。

运行 `uv run alembic upgrade head` 后重启单进程应用。迁移 `0006` 只给 `tickets` 增加可空的 `order_id`，旧工单保持原样。无需重建知识库。暂停中的会话使用相同检查点文件与 `session_id`，重启后仍可通过恢复接口继续。

### 从第六章升级

保留已有 `.env`、知识库和检查点，运行 `uv sync` 与 `uv run alembic upgrade head`。迁移 `0007` 给 `conversations` 增加会话摘要投影和两个历史锚点，并新增 `conversation_summaries` 表；消息原文不改，旧会话可以直接打开。迁移继承现有会话 ID 的字符排序规则；若执行中断，重跑同一命令会保留已添加字段并补齐剩余结构。重启应用后会从模型窗口倒推历史预算，启动日志若出现「上下文预算不足」，按该日志的差额调整窗口或固定开销。

自定义模型名无法查表时，先查看模型服务的 `/models` 目录是否提供 `context_window` 或 `context_length`，据此填写 `MODEL_CONTEXT_WINDOW`；未提供时向服务方核实。

摘要默认复用聊天模型。需要单独用更便宜的模型时再填写：

```dotenv
SUMMARY_MODEL=
SUMMARY_BASE_URL=
SUMMARY_API_KEY=
```

三项分别留空时复用 `LLM_MODEL`、`LLM_BASE_URL`、`LLM_API_KEY`。模型、地址和密钥可以单独覆盖，不会影响主力 Agent 或意图分类。

### Jev 分类与服务范围判断

本机使用 `INTENT_BACKEND=jev_scope`，配置示例也推荐这个模式。它在一次 Jev 请求中同时判断九类意图和是否属于本店客服范围。旧环境省略 `INTENT_BACKEND` 时继续使用 `chat`；原始 `jev` 模式也保留。

```dotenv
INTENT_BACKEND=jev_scope
JEV_API_KEY=填写你的OpenRouter密钥
JEV_BASE_URL=https://openrouter.ai/api
JEV_MODEL=typesafe/jev-1.14
```

| 模式 | 判断方式 | 原意图聊天模型的用途 |
| --- | --- | --- |
| `chat` | 原有九类分类 | 负责每次分类 |
| `jev` | Jev 九类分类 | 不参与分类 |
| `jev_scope` | Jev 九类分类＋独立范围判断 | 范围不明或 Jev 失败时复判一次 |

`jev_scope` 使用范围内概率分流：不高于 0.3 时归“其他”；不低于 0.7 时采用九类结果；中间区间或 Jev 调用、解析失败时由原意图聊天模型复判一次。每个阶段最多五秒，需要复判时总分类预算为十秒；最终失败沿用“其他”固定话术。范围不明时交给原模型仍可能漏判店外业务，已知个案见 [方案验证](dev-notes/jev-guards.md)。

`INTENT_MODEL` 在 `chat` 模式指定主判模型，在 `jev_scope` 模式指定复判模型，留空均复用 `LLM_MODEL`。指代消解、退款售后查询扩写和主力 Agent 继续使用 `LLM_*`。切回原方案时，将 `INTENT_BACKEND` 改为 `chat` 并重启。

分类使用 [OpenRouter Decisions 接口](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request)，地址自动拼接 `/alpha/decisions`，不要填写聊天接口的 `/v1` 地址。Jev 模式使用独立地址与密钥；启动只校验本地配置，不发送请求。缺少密钥、模型名为空或地址无效会直接报错。

trace 记录范围概率、采用或拦截结果、原候选类别、复判是否发生及模型信息。两阶段可取得的 token 用量合并一次。最终 `intent_confidence` 的来源通过 `intent_confidence_source` 区分：范围拦截取范围外概率，范围放行取 Choice 置信度，复判取聊天模型分数。`intent_probabilities` 始终是 Jev 原始九类概率，不是范围拦截后的分布。`INTENT_CONF_THRESHOLD` 不参与这套范围判断。

离线验证可运行 `uv run pytest -q tests/test_jev_scope.py tests/test_jev_integration.py`。原 Jev 接入见 [开发记录](dev-notes/jev-intent.md)，正式范围判断接入见 [开发记录](dev-notes/jev-scope.md)，历史对比结果见 [100 题测评](dev-notes/jev-comparison.md)和 [32 题方案验证](dev-notes/jev-guards.md)。

### 从第四章升级

保留已有 `.env`，先运行 `uv sync` 安装新依赖，再补上两项（省略时使用默认值）：

```dotenv
CHECKPOINT_PATH=data/langgraph-checkpoints.sqlite
AGENT_MAX_STEPS=6
```

检查点文件会在首次启动时创建。补齐上述配置后，继续按[从第五章升级](#从第五章升级)完成分类配置和工单迁移，再重启应用。旧的 `/chat/stream`、引用、低置信度池、RAG 评估和满意度反馈入口保持不变。

### 从第三章升级

保留已有 `.env` 中的模型、密钥和数据库配置，修改或补上：

```dotenv
# 仅旧纯向量库首次升级时设置；已有宠物知识库保留原集合名
MILVUS_COLLECTION=knowledge_hybrid_v1
RETRIEVAL_STRATEGY=hybrid_rerank
RERANK_BASE_URL=https://api.siliconflow.cn/v1
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_MIN_SCORE=0.05
RETRIEVAL_TIMEOUT_SECONDS=60
```

然后运行 `uv sync`、`uv run alembic upgrade head` 和 `uv run python -m app.knowledge.build`。迁移 `0005` 新增 `low_confidence_questions` 表。新 Milvus 集合第一次建立时，会从 MySQL 补齐全部知识块；旧 `knowledge` 集合保留。不要把新集合名继续设成旧的纯向量集合：已有集合不能原地补上 BM25 函数。

重排沿用 `EMBEDDING_API_KEY`。该密钥需要能调用服务商的 `/rerank` 接口和指定模型；重排调用会按服务商规则计费。查询理解和证据判断使用已配置的聊天模型。先查证据、后发布答案，因此答案开始显示前会有等待时间。

### 从第二章升级

保留已有 `.env`，补上硅基流动的嵌入服务密钥：

```dotenv
EMBEDDING_API_KEY=填写你的硅基流动APIKey
```

其余新增项可使用下表的默认值，完整配置示例见 [`.env.example`](.env.example)。配置由 `app/config.py` 统一读取，同名环境变量优先于 `.env`。

升级前备份原 `faq` 表；迁移 `0004` 会删除它，`alembic downgrade 0003` 只恢复空表。原 12 条演示问答曾转为知识文档，现已由六份宠物商品知识替换；自行增加过的问答需先转成知识文档。补齐配置后，按上面的顺序启动容器、迁移、写演示数据并建库。`seed` 只写会话、消息和工单，不写知识块；它与 Alembic 只需要数据库配置。

检查服务：

```bash
curl --fail -sS --max-time 5 http://127.0.0.1:8000/health
# {"status":"ok"}
```

该接口检查应用可响应；MySQL 和 Milvus 的容器健康状态用 `docker compose ps` 查看。

### 新增配置

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHECKPOINT_PATH` | `data/langgraph-checkpoints.sqlite` | LangGraph 对话检查点文件；目录不存在时自动创建 |
| `TOOL_TIMEOUT_SECONDS` | 5 | 内置工具默认超时秒数；同名环境变量与已有 `.env` 值优先 |
| `MCP_TOOL_TIMEOUT_SECONDS` | 10 | MCP 工具发现和执行的超时秒数 |
| `TOOL_MAX_RETRIES` | 2 | 只读暂时性故障的最大重试次数；写操作不自动重试 |
| `MCP_LOGISTICS_URL` | `http://127.0.0.1:8101/mcp` | 物流 Server 地址；空值关闭 |
| `MCP_AFTERSALES_URL` | `http://127.0.0.1:8102/mcp` | 售后 Server 地址；空值关闭 |
| `DEMO_TICKET_DELAY_SECONDS` | 0 | 建单执行前的演示延迟；正常运行保持 0 |
| `AGENT_MAX_STEPS` | 6 | 主力 Agent 每轮最多做几次模型决策；达到上限进入固定兜底 |
| `INTENT_MODEL` | 空 | `chat` 主判或 `jev_scope` 复判模型；为空时复用聊天模型 |
| `INTENT_BACKEND` | `chat`（省略配置时） | 示例推荐 `jev_scope`；另保留 `chat`、`jev` |
| `JEV_API_KEY` | 空 | `jev`、`jev_scope` 必填，使用 OpenRouter 密钥 |
| `JEV_BASE_URL` | `https://openrouter.ai/api` | Jev 接口前缀，自动拼接 `/alpha/decisions` |
| `JEV_MODEL` | `typesafe/jev-1.14` | Jev 模型版本；默认固定版本，不随 latest 自动变化 |
| `INTENT_SMALL_MODEL` | 空 | 成本降级预留，目前不调用 |
| `INTENT_MODE` | `accuracy` | 当前唯一可用模式，`cost` 启动报错 |
| `INTENT_CONF_THRESHOLD` | 0.8 | 成本降级预留，目前不改判意图 |
| `MODEL_CONTEXT_WINDOW` | 0 | 模型上下文窗口；0 表示按 `LLM_MODEL` 前缀查内置表 |
| `CONTEXT_BUDGET_TURNS` | 20 | 目标保留多少轮对话来推导滑窗预算 |
| `MAX_USER_INPUT_TOKENS` | 2000 | 单轮用户输入上限；超限返回 422，请缩短原文 |
| `MAX_OUTPUT_TOKENS` | 10000 | 单轮输出上限，同时传给聊天模型 |
| `SYSTEM_PROMPT_TOKENS` | 700 | system 与工具定义固定开销 |
| `EVIDENCE_TOKENS_PER_CHUNK` | 160 | 每条检索证据的体积估算 |
| `RERANK_TOP_K` | 10 | 重排后进入受控证据的条数 |
| `LAYER1_RATIO` | 0.7 | 滑窗预算中保留原文的层 1 比例 |
| `LAYER2_REPLY_KEEP_CHARS` | 60 | 层 2 客服回答保留的字数 |
| `LAYER2_TOOL_KEEP_TOKENS` | 200 | 层 2 小工具结果原样保留的 token 上限 |
| `TOOL_RESULT_MAX_TOKENS` | 3000 | 单条工具结果回灌模型前的上限 |
| `AGENT_STEP_AI_TOKENS` | 500 | 每步 ReAct 中间 AI 消息的估算体积 |
| `MAX_AGENT_STEPS` | 6 | 与 `AGENT_MAX_STEPS` 等价的上下文预算名称 |
| `SUMMARY_INJECT_SEGMENTS` | 3 | 每次注入最近几段梗概 |
| `SUMMARY_TOKENS_PER_SEGMENT` | 250 | 每段梗概的体积估算 |
| `BUDGET_SAFETY_MARGIN` | 1000 | 预算估算误差余量 |
| `ZH_CHARS_PER_TOKEN` | 1.2 | 中文 token 估算的每 token 字符数 |
| `CONTEXT_WINDOW_MAX_TOKENS` | 0 | 滑窗上限手动封顶；0 表示按公式计算 |
| `HISTORY_MAX_TOKENS` | 2000 | 旧版单层裁剪预算；兼容读取但不再参与三层预算 |
| `SUMMARY_MODEL` | 空 | 摘要模型；空时复用 `LLM_MODEL` |
| `SUMMARY_BASE_URL` | 空 | 摘要接口地址；空时复用 `LLM_BASE_URL` |
| `SUMMARY_API_KEY` | 空 | 摘要接口密钥；空时复用 `LLM_API_KEY` |
| `EMBEDDING_API_KEY` | 必填 | 硅基流动 API Key，缺少时启动报错 |
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | OpenAI 兼容嵌入接口 |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 输出 1024 维、已归一化的向量 |
| `MILVUS_URI` | `http://127.0.0.1:19530` | Milvus gRPC 地址 |
| `MILVUS_COLLECTION` | `knowledge_hybrid_v1` | 混合检索集合名 |
| `RETRIEVAL_TOP_K` | 10 | 不带重排的策略返回数量；重排数量由 `RERANK_TOP_K` 决定 |
| `RETRIEVAL_MIN_SCORE` | 0.55 | 仅纯向量策略的余弦相似度下限 |
| `RETRIEVAL_STRATEGY` | `hybrid_rerank` | `dense`、`bm25`、`hybrid`、`hybrid_rerank` |
| `RERANK_BASE_URL` | `https://api.siliconflow.cn/v1` | 重排接口地址 |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | 重排模型 ID |
| `RERANK_MIN_SCORE` | 0.05 | 未配置正式置信度时，混合重排旧闸的最高分下限；可用来源仍要求达到 max(0.02, 最高分 × 10%) |
| `EVIDENCE_CONFIDENCE_THRESHOLD` | `0.14005528638760248` | 混合重排四信号证据闸阈值；当前 `ch09-linear-v2` 权重的 pet300 校准结果，空值回退旧闸 |
| `EVIDENCE_SELFCHECK` | `true` | 过闸后调用模型检查证据充分性 |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` | 空 | 三项齐全才启用自部署链路观测 |
| `FLYWHEEL_DIR` | `data/ch09` | 飞轮报表、作业锁和日志目录 |
| `RETRIEVAL_TIMEOUT_SECONDS` | 60 | 知识强制检索、退款扩写、证据充分性自评与 `query_faq` 的超时；内置工具默认使用 `TOOL_TIMEOUT_SECONDS`，MCP 使用 `MCP_TOOL_TIMEOUT_SECONDS` |
| `COREFERENCE_TIMEOUT_SECONDS` | 5 | 指代消解等待上限；开启思考后可调至 30 秒，意图分类预算保持原值 |
| `MINING_BATCH_SIZE` | 20 | 每批送给模型的会话数 |
| `DEDUPE_THRESHOLD` | 0.92 | 挖掘去重的相似度下限 |
| `KNOWLEDGE_DIR` | `knowledge` | 知识库录入页读写的材料目录；CLI 建库时用 `--docs` 指向同一目录 |

嵌入模型必须设置 `check_embedding_ctx_length=False`：硅基流动只接受原文，默认的 tiktoken 预处理会先转成 token id。

## 知识库建库

知识文档是带 front matter 的 Markdown：

```markdown
---
title: 退货政策
content_type: policy
---

## 七天无理由退货【关键条款】

签收后 7 天内可以申请无理由退货。
```

`content_type` 取 `faq`、`policy` 或 `manual`。标题末尾写「【关键条款】」会把该块标记为关键条款，标记本身不进正文。

```bash
uv run python -m app.knowledge.build
uv run python -m app.knowledge.build --docs knowledge --batch-size 32
```

`--docs` 指定本次完整的知识文档目录，只读取该目录直属的 `*.md`。目录中消失的文档知识块会从库中删除，因此应传入完整目录，而非只含本次新增文档的临时目录；历史对话挖出的 `qa_mined` 知识块会保留。

如果设置了 `KNOWLEDGE_DIR`，运行 `python -m app.knowledge.build` 时要显式传 `--docs` 指向同一目录。默认的 `--docs knowledge` 与网页目录不同时，建库会按另一个目录同步，可能删除网页材料的文档知识块；`qa_mined` 不受影响。

建库过程：

1. 确保 Milvus 集合存在；集合是新建的，就把全部 done 知识块回退为 pending。
2. 按标题层级切块，在一个事务里同步 MySQL：新块写 pending，已有块跳过，文档里消失的块删除。
3. 被删知识块的 id 从 Milvus 删除。
4. 分批向量化 pending 知识块，以 MySQL 主键为 Milvus 主键，写入向量、检索文本和品类，再回填 `vector_id` 和 done 状态。

向量化中断后重跑同一条命令即可补齐。已经 done 的会跳过；Milvus 写完但 MySQL 未回填时，重跑会对同一主键再次 upsert，不会产生重复向量。删除步骤中断可能留下孤儿向量，重跑不会自动清理这些已从 MySQL 删除的 id；检索会跳过它们，机制见 [ADR 0001](docs/adr/0001-mysql-authoritative-milvus-vectors.md)。

## 知识库录入页

打开 http://127.0.0.1:8000/kb ，可以直接处理 `knowledge/*.md`：

1. 左侧材料清单显示标题、类型、切块数和待补数量。选择材料后查看每块原文、章节路径和关键条款标记。
2. “新增材料”支持上传 Markdown/TXT，或填写标题、类型和整篇正文。页面会先显示切块预览，确认后再保存。
3. 新知识块以 pending 状态写入 MySQL，页面顶部的“补齐待向量化”会分批写入 Milvus。补齐完成前，客服检索不到新块。
4. “检索自测”显示排名、当前策略的分数类型和阈值判断。默认显示重排分；最高分低于 `RERANK_MIN_SCORE` 的整批结果不供客服使用，其余候选分数须达到 `max(0.02, 最高分 × 10%)`。页面同步显示原话、改写、关键词检索文本、重排问题和本次候选门槛。改写只用于召回，重排使用原话。纯 BM25 和 RRF 只按排名，不套用余弦阈值。

上传文件必须是 UTF-8（可带 BOM），只接受 `.md`、`.txt`，单份不超过 1 MiB；手工正文同样按 UTF-8 字节限制 1 MiB。Markdown 没有 front matter 时，标题取文件名；TXT 和手工内容由服务端添加 front matter。服务端生成文件名并只写入配置的知识文档目录直属位置。

保存采用单份材料增量入库，不会删除其他文档或历史挖掘知识块。相同内容再次保存会复用已有文件和知识块，不重置已经完成的向量化状态。文件写入后数据库失败时，材料仍留在清单里，可点“重试入库”。

补齐任务在每个应用进程里只运行一个，重复点击会返回当前任务。任务运行期间不能保存新材料，预览和检索自测仍可使用。应用重启后任务进度记录会清空，数据库里未完成的知识块仍为 pending，再点“补齐待向量化”即可继续。

本机使用单个应用进程，不加 `--workers`。网页操作材料或补齐时，不要同时运行命令行建库、历史挖掘或手工修改材料文件；页面的任务锁只保护当前应用进程。

页面只做新增和查看，不提供编辑、删除、PDF/Word 解析、历史对话上传或定时任务配置。当前知识仅来自六份宠物商品文档，旧演示材料与已挖掘问答已退出在线检索。

## 对话挖知识

只读取人工客服对话导出，不读 AI 客服自己的消息。当前 `knowledge/history/demo-history.jsonl` 是旧演示数据，保持离线。需要挖掘新人工对话时，将已审核的导出放到独立目录，用 `--input` 指定；每个 `*.jsonl` 每行一个会话：

```json
{"conversation_id": "h-001", "messages": [{"role": "customer", "content": "退款多久能到账？"}, {"role": "agent", "content": "通常 1 到 3 个工作日到账。"}]}
```

```bash
uv run python -m app.knowledge.mine --input /path/to/reviewed-human-history
```

任务按文件分批抽取，批次号为“文件名#起止序号”，已处理的批次会跳过。全部批次结束后先向量化 pending 知识块，再按问法聚类：组内保留答案最长的一条、合并不同问法；与已有知识库相似度不低于 `DEDUPE_THRESHOLD` 的整组丢弃。保留项写入 `knowledge_chunks`（`content_type` 为 `qa_mined`）并向量化。

先运行建库命令，再运行挖掘命令，让向量集合和文档知识准备就绪。已处理的导出文件保持内容、顺序和批大小不变；新增会话用新的文件名保存，避免沿用旧批次号而被跳过。定时任务由系统 cron 调度，应用启动本身不会自动执行挖掘。

定时执行示例（先确认 `uv` 的绝对路径，例如 `which uv`）：

```cron
0 3 * * * cd /path/to/MewHelp-ai-customer-service && /path/to/uv run python -m app.knowledge.mine --input /path/to/reviewed-human-history >> knowledge/mine.log 2>&1
```

## 接入不同的模型

应用只使用 OpenAI Chat Completions 协议，切换上游只需要改 `.env`。本章的工具调用依赖上游支持 `tools`，Ollama 需要选用支持工具调用的模型。

| 上游 | `LLM_BASE_URL` 示例 | `STRUCTURED_OUTPUT_METHOD` | 说明 |
| --- | --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | `json_schema` 或 `function_calling` | 填账号可用的模型名 |
| DeepSeek | `https://api.deepseek.com/v1` | 思考模式用 `json_mode`；非思考模式可用 `function_calling` | 思考模式拒绝结构化输出的强制工具选择；Agent 仍按出口绑定工具，自动决定是否调用 |
| Claude | `https://api.anthropic.com/v1` | `function_calling` | 使用 Anthropic 的 OpenAI 兼容入口 |
| Ollama | `http://127.0.0.1:11434/v1` | `function_calling` | 密钥可填任意非空值；模型必须支持工具调用 |

推理强度通过 `LLM_REASONING_EFFORT` 设置，可选 `none`、`low`、`medium`、`high`，默认 `medium`。聊天、意图聊天模型和后台摘要共用此项。嵌入模型单独由 `EMBEDDING_*` 配置，不跟随聊天模型。

2026-10-28 的本机 Qwen3.8-Flash 验收使用以下配置。关闭思考时曾出现编造工具、无关查询和退款正文与按钮不一致，背景与取舍见 [ADR 0009](docs/adr/0009-qwen-flash-reasoning-and-tool-boundaries.md)。

```dotenv
LLM_REASONING_EFFORT=medium
COREFERENCE_TIMEOUT_SECONDS=30
```

`COREFERENCE_TIMEOUT_SECONDS` 只影响指代消解；意图聊天分类仍为 5 秒，Jev 范围判断与复判预算见[意图配置](#从第五章升级)。修改 `.env` 后重启客服进程生效。

`none` 会按实际模型名选择关闭思考的参数：Qwen 系列（模型名包含 `qwen`，不区分大小写）发送 `extra_body={"enable_thinking": false}`；其他模型发送 DeepSeek 兼容的 `extra_body={"thinking":{"type":"disabled"}}`，这些上游需要支持该字段。两种写法都会省略 `reasoning_effort`。`low`、`medium`、`high` 仍按原值发送给上游。参数说明见 [DeepSeek 思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/) 和 [Qwen 思考模式](https://platform.qianwenai.com/docs/developer-guides/text-generation/thinking)。

使用 DeepSeek 思考模式时，把 `.env` 中的 `STRUCTURED_OUTPUT_METHOD` 设为 `json_mode`。该模式通过 JSON 对象返回指代消解、分类和扩写结果，再由程序校验字段；不会关闭 Agent 的业务工具调用。参数说明见 [DeepSeek JSON 输出](https://api-docs.deepseek.com/guides/json_mode/)。

## 验收命令

### 离线验收（不需要 Docker、网络或密钥）

```bash
uv run pytest -q
uv run python -m compileall -q app mcp_servers scripts evaluations
node --check app/web/app.js
git diff --check
uv run python -m scripts.acceptance_ch05 \
  --report-json .scratch/ch05-acceptance/offline.json
uv run python -m scripts.evaluate_intents --dry-run
uv run python -m evaluations.summaries.evaluate
```

`scripts.acceptance_ch05` 用假模型、固定知识报告和临时 SQLite，经过编译图与真实 `/chat/stream`，打印五个场景的 `intent / route / forced_rag / gate / agent_steps / tools / actions / stop_reason`。`evaluate_intents --dry-run` 只用固定序列假模型证明指标、混淆矩阵和错误样例能计算，不代表真实分类效果。默认运行 `uv run python -m scripts.evaluate_intents` 只校验标注集，不调用模型。`evaluations.summaries.evaluate` 默认只检查摘要样例和评分器，不读取 `.env`、不联网。

### 真实服务冒烟（不调用模型、Milvus 或 MySQL 业务写）

按“快速开始”启动后执行：

```bash
curl --fail -sS --max-time 5 http://127.0.0.1:8000/health
# {"status":"ok"}
curl --fail -sS --max-time 5 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/
curl --fail -sS --max-time 5 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/kb
curl --fail -sS --max-time 5 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/rag-eval
```

以上四个请求检查应用响应和静态资源。第五章的已有冒烟结果见 [开发记录](dev-notes/ch05.md#本机服务冒烟)。

### 五场景真实上游验收（需用户授权）

以下请求会调用真实聊天模型、Milvus 检索并写入 MySQL 会话审计；弱证据题还会写低置信度问题池。执行前确认已获得授权和费用许可，并确保服务、MySQL、Milvus 与知识库都已就绪。

| 场景 | 请求 `message` | 期望 trace / 页面 |
| --- | --- | --- |
| 知识过闸 | `退款多久到账？` | `forced_rag=true`，`gate.passed=true`，先 `sources` 后 `token` |
| 订单到物流 | `订单 1001 的物流到哪了？` | 先 `query_order` 再 `query_logistics`；最短流程 `agent_steps=3`，额外决策仍受 `AGENT_MAX_STEPS` 限制 |
| 投诉按钮 | `我要投诉这次售后。` | `actions=transfer_human → create_ticket`，没有工单写入 |
| 闲聊 | `你好` | `route=固定话术`，固定话术，`agent_steps=0` |
| 其他 | `火星殖民地的退款政策是什么？` | `route=固定话术`，`stop_reason=out_of_scope_fixed_reply`，回复「不在本店售后范围内」，不查询、不显示来源或动作 |

第五章历史验收另测两条口语问法：「钱咋还没回我卡里，正常要等多久？」重排 0.109 仍过闸；「我要报销，电子票咋弄？」走业务出口正常回答。证据在 [`.scratch/ch05-acceptance/scope-live.json`](.scratch/ch05-acceptance/scope-live.json)。

单个请求可这样发：

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"订单 1001 的物流到哪了？","session_id":"ch05-real-order"}'
```

真实意图评估必须显式传 `--live`，并事先取得模型调用授权：

```bash
uv run python -m scripts.evaluate_intents --live
```

真实摘要评估也必须显式允许联网，并将报告写到新路径：

```bash
uv run python -m evaluations.summaries.evaluate \
  --allow-real-model \
  --output data/summary-eval/ch07-real-20261025.json
```

脚本用 `app.model.build_summary_model` 构造模型，用 `app.services.summary.summary_messages` 和生产 `SUMMARY_PROMPT` 组装订单、手机号、商品、诉求和未解决问题样例，再用 `SummaryResult.model_validate_json` 检查严格 JSON、实体不编造、关键事实、长度和不寒暄。运行说明见[会话摘要评估](evaluations/summaries/README.md)。

结构化提取仍可使用：

```bash
curl -s http://127.0.0.1:8000/aftersales/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"订单 1001 的卫衣小了，我想换大一码，最好这周就能寄到"}'
```

## 浏览器验收

1. 打开 http://127.0.0.1:8000/ ，输入“订单 1001 的物流到哪了？”。应依次出现「查订单 · 1001」和「查物流 · TRK…」两个工具状态，最终回答带物流进度。
2. 点“开新对话”，问“退货政策是什么？”。答案开始前收到 `sources`，正文附可点击的 `[1]` 引用；点击可查看原文和章节。
3. 点“开新对话”，发送“我要退款”。看到订单卡片后点选待发货订单，确认同一条消息继续回答；点击“申请退款”，选原因并提交，确认出现工单号。再测不选订单直接发新问题，旧卡片应停用。
4. 点“开新对话”，输入“我要投诉”。回答下按顺序出现“转人工”“建工单”两个独立按钮。点“转人工”只在本地显示“已转接人工客服”和“客服小猫”问候；点“建工单”打开空表单，类别和描述都必填，取消、遮罩和 Esc 都不建单；只有提交表单才请求建单接口。
5. 点“开新对话”，输入“你好”。只出现固定客服话术，没有工具徽章和动作按钮。
6. 弱证据问题应显示固定兜底，只建议补充商品型号或具体情况；不带引用，也不出现动作按钮。
7. 开两个不同问题的会话，确认侧栏按新到旧排列且显示首问预览；切回旧会话能看到完整历史并继续追问。「已摘要」徽标只在后台摘要成功后出现；页面可见时每 15 秒刷新，切回页面时也会刷新。
8. 使用“三层上下文与预算”的整组演示配置，连续聊到触发压缩；确认回复不被摘要任务阻塞，再用“最开始那个订单后来怎么说”检查跨滑窗指代。`model_ctx`、`history_ctx` 和摘要日志应写入 `log/app.log`。

第 7、8 项已在 2026-10-25 用真实聊天、Jev、摘要模型和 Playwright 完成端到端验收，结果见[真实模型端到端验收](dev-notes/ch07.md#真实模型端到端验收)。

第九章验收还需检查：

- 对回答点 👎，等“已反馈”后运行 `make flywheel`，在 `/review` 找到归并缺口并展开原话和当轮证据。批处理会调用模型；刷新后再对旧回答反馈，证据仍应对应旧轮。
- 在 Langfuse 按会话查请求，展开知识检索或订单工具节点；在 `/observability` 重跑成本账，查看作业日志和更新后的意图用量。
- 完整“未知问题→核准发布→再次回答”用隔离验收命令验证，避免往正式知识库写测试答案；命令见[第九章运行说明](#第九章观测与数据飞轮)。

## 接口说明

### `POST /chat/stream`

请求体：

```json
{"message": "顾客消息", "session_id": "可选"}
```

响应为 `text/event-stream`：

| 事件 | 内容 |
| --- | --- |
| `session` | 本轮的会话 ID |
| `token` | 本次新增的文本 |
| `tool_start` | `{id, name, label, args}`，工具开始执行 |
| `tool_end` | `{id, name, ok, attempts, status}`；`attempts` 为执行次数，统一工具节点的 `status` 为成功、失败、超时、校验拦下或权限拒绝；订单前置节点暂为 `null` |
| `sources` | `{sources: [{citation, id, answer, section_path, category, url, ...}]}`，来自知识或退款政策证据闸，或业务出口成功的 `query_faq`，在首个 Agent `token` 前发送 |
| `actions` | `{items: [...]}`，按 `refund_form`、`transfer_human`、`create_ticket` 排序；退款动作另带 `order_id` |
| `interrupt` | 订单选择为 `{kind:"select_order", orders:[...]}`；工单确认为 `{kind:"confirm_ticket", tool_call_id, confirmation_id, preview:{ticket_type, description}}`。本轮暂停，流正常结束，不发 `done` |
| `done` | 本轮消息审计写入成功后发送，携带 `{turn_id:"稳定轮次标识"}`，用于后续反馈 |
| `error` | 模型或数据库等未受控异常，流结束；不发送 `done`，清理该会话检查点，恢复以 MySQL 已提交历史为准 |

`message` 为空返回 422。传不存在的 `session_id` 时，以该 ID 新建会话。

知识回答的 `token` 在证据闸通过、Agent 生成完成且引用校验通过后发送；前端仍逐字显示。漏引或乱引时先按本轮证据重写一次，仍不合格才只发送固定兜底，不发送 `sources`。`sources` 在第一个 Agent `token` 前发送，编号只对本轮回答有效；业务出口调用 `query_faq` 时，结果同样带本轮编号并发送来源。`GET /knowledge/chunks/{id}` 返回当前知识块 JSON，`GET /knowledge/chunks/{id}/view` 显示原文页面；知识块删除后返回 404。点击回答中的引用编号，会在编号附近展示来源浮层，内容为回答时随响应携带的原文。再次点击该编号、点击浮层外、点击“关闭”或按 Esc 可收起；滚动对话、调整窗口或开始新对话也会收起。浮层内可滚动长原文，并通过“打开原文知识块”查看原文页面。

一轮正常事件的相对顺序是：`session` → 工具事件（如有）→ `sources`（如有）→ `token` → `actions`（如有）→ `done`。`sources` 可能在知识证据过闸后出现，也可能在业务出口成功调用 `query_faq` 后出现；两者都在首个 Agent token 前。`actions` 只来自最终 State，放在最后一段 token 之后；没有动作时不发这个事件。分类 JSON、工具参数和工具回合正文不会进入 `token`。

### 检查点与失败清理

同一会话的普通请求与恢复请求共用一把锁，不同会话可以并行。订单选择或工单预览暂停时都保留检查点、不写本轮消息审计，恢复成功后再提交原问题、工具调用记录和回答。

暂停时改发新消息：订单选择记录原问题和“请选择要办理的订单”；工单预览记录取消提示，并将待确认调用以“权限拒绝”写入工具审计。之后删除旧检查点，从 MySQL 重建历史；旧卡片不能继续恢复。

成功轮在最后的 `audit` 节点把用户消息、最终回答和 assistant 消息上的工具调用参数一次提交到 MySQL，之后才发送 `done`。工具结果只留在完整检查点中，不回灌历史时作为新消息原样发送。步数用尽、空回答或知识引用不合格时，系统改用固定兜底完成本轮，照常审计。

未受控异常、取消或未完成时客户端断开会触发该会话的 SQLite 检查点清理；正常发完 `interrupt` 后结束请求会保留暂停态。消息审计提交前出错时，本轮不保存部分消息；已经提交的成功记录保留。下一轮缺少检查点时，系统从 MySQL 已提交历史与分层锚点恢复；只有工具调用、没有工具结果的消息会转成文字标识。

有检查点后，检查点保留完整历史。每次调模型前另按层 1、层 2、层 3 和滑窗预算拼一份精简上下文，裁剪结果不写回检查点。旧会话没有分层锚点时退化为单层原文加 token 裁剪。

检查点文件只适合当前单进程本机运行。保留该文件并继续使用相同 `session_id`，应用重启后可续接会话；刷新聊天页后，侧栏会从 MySQL 列出已存会话，可点选继续。聊天检查点与评估结果分开保存，评估续跑使用 `RAG_EVAL_DIR` 中的快照。

### 对话工具参数

Agent 按当前注册快照和出口规则绑定工具。知识出口不绑定 `query_faq`，退款售后出口不重复绑定订单、商品与知识查询；`create_ticket` 只在业务数据出口可用，执行仍须顾客明确要求和前端确认。

| 工具 | 入参 | 返回与约束 |
| --- | --- | --- |
| `query_order` | `order_id` | 订单状态、商品、金额、收货城市和 `tracking_no`；未发货或已取消订单的 `tracking_no` 为空 |
| `query_logistics`（物流 MCP） | `tracking_no` | 承运商、状态、当前位置、预计送达和轨迹；订单号不能替代物流单号，传订单号会在参数校验阶段被拒绝 |
| `query_product` | `product_id` | P1000 系列演示商品的价格和库存；MH- 系列型号规格走知识检索 |
| `query_faq` | `keyword`、可选 `category` | 业务数据出口的常见问题工具；成功结果会按知识块 ID 去重并映射为 `sources`；知识和退款售后出口不绑定，由强制检索代替 |
| `query_warranty`（售后 MCP） | `order_id` | 演示在保状态和保修期限 |
| `query_return_status`（售后 MCP） | `order_id` | 演示退货处理进度 |
| `query_promotions` | 无 | 演示优惠活动，也是新增内置模块的登记示例 |
| `create_ticket` | `ticket_type`、`description` | 类型须为诉求类型枚举，描述为 1–500 字且非全空白；先展示预览，确认后返回真实工单号 |
| `suggest_actions` | `actions`，1–3 个合法动作 | 只写动作建议；退款动作的订单号由状态提供，不转接、不建单 |

### `POST /api/actions/resume`

两个暂停流程共用此入口，响应仍为 SSE；请求体只选其中一种：

```json
{"session_id":"当前会话 ID","order_id":"本次卡片中的订单号"}
```

```json
{"session_id":"当前会话 ID","confirmation_id":"本次工单预览返回的标识","confirmed":true}
```

工单取消时传 `confirmed:false`。确认值必须是布尔值，不能与 `order_id` 同传，否则返回 422。`confirmation_id` 由服务端为每次预览独立生成，不能用模型的 `tool_call_id` 代替；参数仍取服务端保存的预览，恢复请求不接受修改工单内容。

没有待恢复操作、操作类型不匹配、确认标识过期或跨会话使用时，返回 HTTP 409。所选订单不属于本次列表时，流返回 `error` 并清理检查点，原问题不写消息审计。恢复成功后发送工具结果、回答、可选动作和 `done`；重复恢复不能再次创建工单。取消的工具结果为权限拒绝，主力 Agent 回复取消。

### `POST /api/actions/create-refund`

```json
{"session_id":"当前会话 ID","order_id":"1003","reason":"不想要了（七天无理由）","description":"可选补充说明"}
```

`reason` 固定为不想要了（七天无理由）、质量问题、尺码或规格不合适、与描述不符、发错货、少件漏件、其他。订单号沿用业务工具的 1–32 位字母数字格式，补充说明最长 500 字。

成功返回 HTTP 200 和 `{"ticket_no":"TK..."}`。工单类型固定为“退货退款”，保存订单号、原因和补充说明；会话不存在返回 404，参数无效返回 422。和普通建单一样，接口当前没有服务端幂等键，前端会禁用重复提交。

### `POST /api/actions/create-ticket`

顾客在工单表单确认后调用：

```json
{"session_id":"当前会话 ID","ticket_type":"投诉","description":"订单一直未处理，希望人工跟进。"}
```

`ticket_type` 固定为退货退款、仅退款、换货、补发、维修、投诉、咨询、其他之一；`session_id` 和 `description` 不能为空白，描述最长 500 字。成功返回 HTTP 200 和 `{"ticket_no":"TK..."}`，只写一张工单，不改变会话状态，也不代表转人工。无效类别或空白字段返回 422，会话不存在返回 404。当前接口没有幂等键：前端会禁用重复提交，但网络重试仍可能创建第二张工单。

### `POST /aftersales/extract`

请求体 `{"text": "售后描述"}`，返回 `order_id`、`request_type`、`expected_solution`。`request_type` 固定为：退货退款、仅退款、换货、补发、维修、投诉、咨询、其他。模型输出不符合约定格式时返回 502。

### 会话侧栏接口

`GET /api/conversations?user_id=guest` 返回最多 50 个会话，新的在前。每项含 `id`、`created_at`、首条用户消息预览 `preview` 和 `has_summary`。`user_id` 省略时为 `guest`。

`GET /api/conversations/{id}/messages` 按消息 ID 升序返回该会话的 user、assistant 正文，不返回工具字段；会话不存在时返回 404。传 `?include_ids=true` 时额外返回消息 `id`；聊天页用它与轮次证据关联，不改变旧调用的返回结构。两个接口只读，当前本机演示不做鉴权。

### 反馈、缺口审核与观测接口

| 方法与路径 | 请求与用途 |
| --- | --- |
| `POST /api/feedback` | `{conversation_id, turn_id, rating:"up"或"down"}`；服务器校验轮次归属，原问题取自该轮记录；成功返回 `{ok:true}`，重复点踩不重复入池 |
| `GET /api/feedback/turns/{conversation_id}` | 返回 `{turn_id, message_id}` 数组，用于恢复历史回答的反馈入口 |
| `GET /api/review/queue` | `status=待审`（还支持通过、驳回、全部）、`page=1`；按出现次数降序返回缺口 |
| `GET /api/review/{id}` | 缺口详情及归并原话、入口、原因和召回快照；`page` 分页查看原话 |
| `POST /api/review/{id}/approve` | `{approved_answer:"核准答案"}`；同步写入知识材料并向量化，成功后才通过 |
| `POST /api/review/{id}/reject` | 驳回待审缺口，不发布知识 |
| `GET /api/observability/overview` | 成本与校准报表、最近十轮评估、审核数量和作业状态 |
| `POST /api/observability/jobs/{name}` | 白名单 `cost-report`、`eval-flywheel`、`calibrate-confidence`；评估和校准须传 `{confirmed:true}`，受理返回 202 |

反馈引用的轮次或审核项不存在时返回 404，重复审核、发布中换答或作业冲突返回 409，发布故障返回 502 并保留待审状态。上述接口沿用本机可信后台边界，没有独立的人员权限系统。

### `GET /health`

返回 `{"status":"ok"}`，不调用模型。

### 知识库管理接口

| 方法与路径 | 作用 |
| --- | --- |
| `GET /api/kb/materials` | 材料清单和全库统计 |
| `GET /api/kb/materials/{name}` | 材料原文和切块 |
| `POST /api/kb/materials/preview` | 手工内容切块预览，不写库 |
| `POST /api/kb/materials/preview/upload` | 上传内容切块预览，不写库 |
| `POST /api/kb/materials/manual` | 保存手工材料 |
| `POST /api/kb/materials/upload` | 保存上传材料 |
| `POST /api/kb/materials/{name}/retry` | 重试单份材料入库 |
| `GET /api/kb/status` | 知识块、补齐任务和检索阈值 |
| `POST /api/kb/vectorize` | 启动或复用全库补齐任务 |
| `GET /api/kb/vectorize` | 查询补齐进度 |
| `POST /api/kb/search` | 检索自测，请求支持 `{"query":"问题", "category":"精确品类，可省略"}`；品类在召回前过滤 |

## 数据表

| 表 | 内容 |
| --- | --- |
| `knowledge_chunks` | 知识块原文、分类、问法、答案、章节路径、关键条款标记、前后块指针和向量化状态 |
| `qa_extraction_staging` | 历史对话抽取的暂存问答，按批次记录抽取、保留或丢弃状态 |
| `conversations` | 会话壳：会话 ID、用户、处理状态、最近梗概投影、摘要覆盖锚点和层 1 起点锚点 |
| `messages` | 消息流水：user / assistant 及历史 tool 行；新轮保存正文和 assistant 工具调用参数，工具结果留在检查点 |
| `conversation_summaries` | 只追加的会话梗概段：会话、段号、起止消息 ID、内容和创建时间 |
| `tool_audit_logs` | 调用所属会话、tool_call_id、工具名、来源与 MCP Server、参数、500 字结果摘要、状态、错误、重试次数、耗时和时间；无外键，写入失败不影响执行 |
| `tickets` | 工单号、关联会话、可空的 `order_id`、问题描述、类型、状态、创建时间；退款工单保存订单号 |
| `low_confidence_questions` | 原话、会话、入池入口、原因、时间，及 `retrieved_chunks` 召回快照、`matched_review_id` 归并落点、`turn_id`；同入口同轮不重复入池 |
| `turn_evidence` | 成功轮的稳定 ID、用户问题、最终回答、召回快照、意图和客服消息 ID；用于旧轮反馈，独立于检查点 |
| `review_queue` | 标准化问题、示例答案、出现次数、审核状态（待审／通过／驳回）和核准答案；一行一个去重缺口 |
| `eval_runs` | 完成轮次的触发方式、题数、指标 JSON 和时间；指标包含有效样本数及版本信息 |

原 `faq` 表在迁移 `0004` 中退役，常见问题改写为知识文档。表结构由 Alembic 管理；`python -m app.db.seed` 可重复执行，不会重复插入演示数据。

LangGraph 检查点不在 MySQL 表里，单独存放在 `CHECKPOINT_PATH` 指向的 SQLite 文件。它保存完整运行时 State，包括检查点内的工具结果；MySQL 的 `messages` 只保存用户正文、客服正文和 assistant 消息上的工具调用参数。成功轮的历史原文和分层锚点仍以 MySQL 为准。

## 开发与测试

```bash
uv run pytest -q
uv run python -m compileall -q app scripts evaluations
node --check app/web/app.js
git diff --check
```

推送 `main` 或提交 PR 时，GitHub Actions 会跑 pytest、`compileall`、`node --check` 和离线浏览器场景。浏览器步骤使用 Playwright 1.62.1 与 Chrome，不调用真实模型。`git diff --check` 仍在本地收尾时执行。自动化与前置探测记录见[开发记录](dev-notes/ci-preflight.md)。

测试使用假模型、临时 SQLite、临时知识目录、内存向量库和假嵌入，无需 Docker、密钥或 Milvus。MCP 集成测试会启动本机子进程并访问回环 HTTP，不调用外部模型或业务系统。当前覆盖九类分流、指代与订单号来源校验、多查询检索和证据闸、引用修复、三层预算、轮末结算、后台摘要、暂停重启、非法与重复恢复、断开清理、会话接口、退款工单和迁移；已有的业务工具、普通建单、录入页、评估和反馈测试继续保留。

浏览器测试需要 Playwright；可以临时安装到 `/tmp`，不改项目依赖：

```bash
mkdir -p /tmp/mewhelp-playwright
npm install --prefix /tmp/mewhelp-playwright playwright@1.62.1
# 未安装 Chrome 时，先由 Playwright 安装；Linux 同时补齐系统依赖
/tmp/mewhelp-playwright/node_modules/.bin/playwright install --with-deps chrome
NODE_PATH=/tmp/mewhelp-playwright/node_modules \
  node --test tests/browser/*.cjs
```

默认意图评估集仍为第六章的 `evaluations/intents/ch06-intents.jsonl`；第八章新增人工意图样例在 `evaluations/intents/ch08-intents.jsonl`。运行方式与九类边界见[意图评估说明](evaluations/intents/README.md)，第八章真实结果见[验收记录](dev-notes/ch08-live-20261026.md)。旧标注、截图和报告保留为历史资料。

会话摘要样例在 `evaluations/summaries/samples.jsonl`，默认离线自检和真实模型命令见[摘要评估说明](evaluations/summaries/README.md)。

项目结构：

```text
app/
  agent/         # LangGraph 状态、确定性节点、ReAct Agent、运行时
  api/           # 路由与依赖
  services/      # 售后提取、历史裁剪、会话摘要和聊天事件；旧聊天编排已退役
  repositories/  # 会话、消息、知识块、工单和工具审计读写
  knowledge/     # 切分、建库、向量化、检索、挖掘
  rag_eval/      # 页面与 CLI 共用的评估引擎、快照和结果
  tools/         # 自动扫描的 builtin/、MCP 发现、注册中心、统一执行与权限校验
  db/            # 模型、引擎、Alembic 配套、演示数据
  web/           # 零构建聊天页
                 # kb.html / kb.css / kb.js：本机知识库录入页
                 # rag-eval.html / rag-eval.css / rag-eval.js：四策略报告页
  config.py      # .env 配置与启动校验
  model.py       # 聊天、嵌入和重排模型的唯一构造入口
  prompts.py     # 客服、提取与挖掘 Prompt
  factory.py     # 应用装配
  main.py        # uvicorn 入口
knowledge/       # 知识文档与历史对话导出
evaluations/     # pet300、意图/指代/扩写标注和会话摘要样例
scripts/         # 裸 ReAct 演示、意图评估、章节验收与 MCP 进程管理
mcp_servers/     # 独立的物流、售后 Streamable HTTP mock Server
migrations/      # Alembic 迁移
compose.yaml     # MySQL 8.4 + Milvus
tests/
docs/
dev-notes/
.scratch/ch01/   # 第一章 spec、计划、任务卡
.scratch/ch01-web/   # 第一章聊天页 spec、计划
.scratch/ch02/   # 第二章 spec、计划、任务卡
.scratch/ch03/   # 第三章 spec、计划、任务卡
.scratch/ch04/   # 第四章 spec、计划、任务卡及历史评估证据
.scratch/kb-entry/ # 知识库录入页 spec、计划、任务卡
.scratch/rag-eval/ # 评估页 spec、计划、任务卡
.scratch/retrieval-query-fix/ # 原话重排修正与验收证据
.scratch/pet300-conflicts/ # 标注、知识冲突修正与验收证据
.scratch/ch05-acceptance/ # 五场景与意图评估的离线输出
.scratch/ch06-acceptance/ # 第六章评估报告、退款链路事件与截图
```

## 六份知识文档与恢复

基础知识包括 `product-specs.md`、`product-faq.md`、`after-sales-manual.md`、`returns-policy.md`、`billing-shipping.md`、`member-benefits.md`。初始文档来自 `/Users/yycy/Downloads/python/data/kb`；当前正文已按 [pet300-v2 修正标准](evaluations/pet300/README.md)统一运费并说明未规定的费用、功能和时限。`knowledge/` 还包含 MewHelp 退款表单说明及后来录入的知识材料。

2026-10-23 的 [替换与修正记录](dev-notes/pet300-conflicts.md)保存了集合 `knowledge_pet_20261023_083455_ba90fe` 的验收状态：52 个知识块，待向量化为 0。旧 `qa_mined` 与抽取暂存候选已备份后退出在线库。当前集合由 `MILVUS_COLLECTION` 配置，知识块和待补数量可在 `/kb` 查看；旧演示历史保持离线。

需要再次完整替换时，先准备已经核对过业务规则的六份来源文档。下载目录中的初始文档仍是修正前版本，直接用于替换会覆盖当前规则。脚本先备份、构建新集合并核对主键，再切换；旧文件移入系统废纸篓，旧集合保留：

```bash
uv run python -m app.knowledge.replace --source /path/to/reviewed-kb
# 恢复冲突修正前的六份知识文件、知识块与集合配置
uv run python -m app.knowledge.replace --restore data/kb-backups/20261023-083455-ba90fe
# 恢复首次六份文档替换之前的旧知识（更早版本）
# uv run python -m app.knowledge.replace --restore data/kb-backups/20261023-033955-281564
```

替换或恢复前停止应用和知识写入任务，完成后重启应用。恢复只处理知识数据，不改会话、消息、工单和低置信度池。备份目录包含恢复清单与数据库快照，应随本地数据一起保管。

## RAG 检索与生成质量评估

打开 http://localhost:8000/rag-eval ，选择“检索 + 生成评估”，再点“运行全部”或“运行本桶”。确认框会显示题目数、生成与裁判模型、并发数和付费调用提示。页面默认端到端模式，也可选择“仅检索评估”。

- 检索段：四策略各测一遍，300 题共 1200 个组合。MRR、Recall@5 和证据覆盖使用章节与原文计算。
- 生成段：只测“混合 + 重排”，300 题各生成一份证据回答。生成与裁判均使用 `LLM_*` 配置，具体模型以运行快照为准。
- 检索与生成逐题衔接：某题的混合重排结果保存后，立即生成与评分，不等其他题检索结束。同一题仍按“检索 → 生成 → 裁判”执行。
- 查询改写、生成与裁判共享 `RAG_EVAL_CONCURRENCY` 上限，默认 10，范围 1–32；不是每一段各占 10。查询计划中的嵌入也在该名额内完成，重排与知识库检索不占聊天模型名额。

页面在检索图表下显示答案要点覆盖图、完整回答率、忠实度和库外问题拒答通过率，不提供全部题目的逐题答案列表；仅在台账中展开裁判标记的个案。JSON 导出包含答案、实际证据与逐项裁判依据；Markdown 导出包含汇总指标和台账。

### 怎样读生成指标

| 指标 | 口径 |
| --- | --- |
| 答案要点覆盖率 | 每题正确表达的标准要点数 ÷ 标准要点总数，再按题平均；可答题被拒答记 0 |
| 完整回答率 | 可答题中覆盖全部标准要点的比例 |
| 忠实度 | 每题有本轮证据支持的事实数 ÷ 事实总数，再按题平均；拒答和无事实答案不参与 |
| 库外问题拒答通过率 | 标注为应拒答的题目中，明确拒答且未夹带无依据事实的比例 |

每项显示有效样本数。失败不计零分，也不算正确拒答。库外拒答按 `should_refuse` 标注判断，不直接按分桶名判断。生成模型不读取标准要点；裁判独立读取最终答案、实际证据和标准要点，由程序检查逐项结果并计算分数。

新裁判先区分事实、一般建议、补充信息请求、权限与不确定性说明。只有事实进入忠实度和编造候选；产品操作、费用、资格条件和政策例外即使写成“建议”，仍需证据支持。裁判必须摘录答案原文，程序只允许空白差异，摘录失真记为失败。JSON 的 `judgment` 保留原有字段，并增加 `rubric_version` 和完整的 `statement_reviews` 分类依据。

聊天 Agent 和评估生成共用 `FACTUAL_BOUNDARIES` 中的事实边界：不混用不同权益或型号的规则，不猜价格、费用和操作步骤，不用“以实际进度为准”弱化规定时限。评估的额外生成规则要求：证据明确写明某个子问题未规定时，说明未知并回答其他有依据的部分；核心完全无依据时拒答。

页面保留“上线管线表现”这一名称，实际评估范围是 `answer_from_evidence` 的证据回答流程：筛选可用来源、分配引用编号，由 `EvidenceGuard` 判断充分性并生成答案，再校验引用，失败时统一拒答。当前聊天图由 `app/agent/` 的固定流程、正式证据置信度／策略分数闸、生成前自评和 ReAct Agent 生成，两者复用检索、来源筛选与编号和事实边界。评估不运行整张聊天图，不评估意图分流、业务工具或动作，也不写入会话、工单或低置信度池。

### 审阅编造个案

“上线管线表现”下方的“编造个案台账”只显示页面上方当前选中的运行记录，汇总其中的“混合 + 重排”端到端结果，默认只看待审阅。每页显示 20 个个案，可切换其他审阅状态。

数量分为“涉及题目数、裁判标记陈述数、人工确认编造数”。一题可能有多条标记；裁判标记不是人工确认。统计只覆盖当前运行，列表数量对应当前审阅状态。全部标记审阅完成后，该题退出待审阅列表，仍可在全部状态中查看。

展开个案，查看生成答案、裁判标记的陈述、判断理由和当时的证据快照。每条陈述可独立保存“确认编造、裁判误判、暂无法判断”，也可恢复待审阅，并附可选备注。人工结论单独保存，不改原裁判分数。审阅中轮询不会覆盖输入，保存失败可保留输入重试。

JSON 下载包含逐条人工审阅记录，Markdown 下载包含台账和人工结论。在上方切换到任一历史运行后，该次运行的混合重排裁判结果都可审阅，不重新调用模型。其他策略的原始数据和已存审阅记录保留，不进入台账。接口和保存说明见 [编造个案台账](dev-notes/hallucination-ledger.md)。

### 从命令行运行

下面命令会调用真实服务并产生费用；CLI 未传 `--mode` 时仍只跑检索。

```bash
# 四策略检索 + 混合重排生成与裁判
uv run python -m app.rag_eval.cli --mode end_to_end
# 先测单题或指定分桶
uv run python -m app.rag_eval.cli --mode end_to_end --ids B1
uv run python -m app.rag_eval.cli --mode end_to_end --buckets B_model E_multi
# 只跑检索（兼容原用法）
uv run python -m app.rag_eval.cli
# 知识、标注、模型配置与实现均未变化时继续
uv run python -m app.rag_eval.cli --resume RUN_ID
```

API `POST /api/rag-eval/runs` 新增可选字段 `mode`：`retrieval` 为默认值，`end_to_end` 增加生成评估。运行信息分别返回 `retrieved / total`、`generated`、`generation_completed / generation_total` 和两段失败数。报告新增 `quality`，原检索 `series` 保持不变。

CLI 和页面共用任务锁、知识快照、查询计划和 SQLite 结果，`RAG_EVAL_DIR` 默认 `data/rag-eval`。停止后不启动新题，执行中的调用完成后保存。裁判失败再续跑会复用已保存答案；成功的检索组合和裁判结果不会重跑。知识、题目、模型、阈值或相关实现变化后必须新建运行。

评估集见 [pet300-v2 标注与依据](evaluations/pet300/README.md)，保留原始 300 题，A/B/C/D/E 各 60 题，以及 v1 标注。当前 33 题的 37 条标注问题已修正，待处理冲突为 0；页面保留修正理由与知识依据。旧 20 题材料仅作历史记录。MRR 按必需章节组最早命中的排名倒数取平均；Recall@5 计算 Top-5 覆盖的必需章节组比例；证据覆盖机械匹配 Top-10 原文中的标准要点和标注同义写法。应拒答题不参与检索指标；修正后 D3、D30 可答，A28、A47 应拒答。

历史运行保留当时的快照和结果。此前暂停的 `b22f34d086804a0cbb19fefc7d2f5a45` 使用修正前快照，检索 1200/1200、生成 72/1200、0 失败；该运行不自动恢复，也不改写其结果；旧生成运行只读，新功能须新建运行。纯检索历史显示“未运行生成评估”。

实现与验收见 [生成质量评估记录](dev-notes/rag-generation-quality.md)。
裁判分类、生成约束与小样本复评题号见 [误报修正记录](dev-notes/rag-judge-fix.md)；24 题真实复评的指标、改善与剩余漏查见 [真实复评记录](dev-notes/rag-judge-recheck-20261024.md)。规则修改仅用于新建运行，历史答案、标记、分数与人工结论不重算。

## 本章边界

- 指代消解依赖模型；失败时保留原话，订单相关结果置空。第六章的已知未命中继续见[评估记录](dev-notes/ch06.md#真实模型评估)。
- 主力 Agent 默认最多 6 次模型决策、每次最多 3 个工具调用；达到上限进入固定兜底，不跨轮保留未完成的工具计划。
- 三层上下文只压缩当前会话。梗概不跨会话共享，不生成用户画像，也不做按主题重要度的语义历史检索。
- 检查点使用单文件 SQLite，只支持当前单进程本机运行；后台摘要任务也在进程内。多实例部署需要另换共享检查点和任务机制。暂停轮保留检查点，失败轮清理，成功轮以 MySQL 审计为准。
- 没有分层锚点的旧会话退化为单层原文加 token 裁剪；成功轮会继续结算可用的新边界，但不会回填旧检查点中的工具结果。
- 普通建单与退款表单端点没有幂等键。聊天预览在当前会话锁内验证唯一确认标识并拒绝重复恢复；业务写入与检查点提交之间没有分布式事务，写超时后须先核实。
- `bm25` 和 `hybrid` 的分数闸只要求召回非空；RRF 和 BM25 分数不能套用余弦或重排阈值。
- Agent 先拿到完整模型响应再发最终 token，首字延迟高于真正逐 token 输出；这是为了避免工具回合正文和内部 JSON 泄漏。
- 问题池按批处理进入待审队列；模型示例答案只供审核参考，须人工核准后发布。定时调度需自行安装 cron，应用不自动启动调度器。
- 知识库录入页只在本机使用，只做新增和查看；不做编辑、删除、版本管理与多租户。
- 订单和商品工具按编号返回演示数据；物流工具按可复现的发货记录查询，不接真实业务 API。
- 会话侧栏只使用本机演示用户 `guest`，不提供登录、用户隔离、会话重命名、删除或搜索。
- 服务没有认证和限流，只在本机或可信内网运行。
- 当前 Compose 将 MySQL 的 3306 端口映射到所有主机网卡。只供本机使用时，应改为 `127.0.0.1:3306:3306` 并重建 MySQL 容器后生效；变更前安排应用停用时间。

## 文档

- [业务数据路径常见问题引用修复与验收](dev-notes/faq-citations.md)
- [第九章需求与验收 #30](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/30)
- [第九章开发与真实验收](dev-notes/ch09.md)
- [轮次证据与飞轮发布决策](docs/adr/0008-observability-and-flywheel.md)
- [第八章需求与验收 #29](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/29)
- [第八章开发记录](dev-notes/ch08.md)
- [第八章真实模型验收](dev-notes/ch08-live-20261026.md)
- [动态工具与工单确认决策](docs/adr/0007-dynamic-tools-and-ticket-confirmation.md)
- [人工意图新增样例](evaluations/intents/ch08-intents.jsonl)
- [第七章需求规范与任务图](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/24)
- [第七章上下文与后台摘要任务 #26](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/26)
- [第七章开发记录](dev-notes/ch07.md)
- [三层上下文与摘要决策](docs/adr/0006-three-layer-context-and-summary.md)
- [会话摘要离线样例与评估](evaluations/summaries/README.md)
- [第六章需求与验收](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/18)
- [第六章开发记录](dev-notes/ch06.md)
- [正式分流器与退款售后决策](docs/adr/0005-intent-routing-refund-flow.md)
- [第六章历史意图、指代与扩写标注集](evaluations/intents/ch06-intents.jsonl)
- [第五章需求规范](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/8)
- [第五章实现计划](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/9)
- [第五章开发记录](dev-notes/ch05.md)
- [Workflow + ReAct 架构决策](docs/adr/0004-workflow-react-agent.md)
- [第五章七类意图历史标注](evaluations/intents/ch05-intents.jsonl)
- [第四章需求规范](.scratch/ch04/spec.md)
- [第四章实现计划](.scratch/ch04/plan.md)
- [第四章开发记录](dev-notes/ch04.md)
- [混合检索存储决策](docs/adr/0003-milvus-hybrid-search.md)
- [300 题评估集与评分标准](evaluations/pet300/README.md)
- [评估页演进与历史结果](dev-notes/rag-eval.md)
- [原话重排与检索诊断](dev-notes/retrieval-query-fix.md)
- [pet300 标注与知识冲突修正](dev-notes/pet300-conflicts.md)
- [十题重排与回答耗时记录](.scratch/rag-latency/report.md)

- [知识库录入页需求规范](.scratch/kb-entry/spec.md)
- [知识库录入页实现计划](.scratch/kb-entry/plan.md)
- [知识库录入页开发记录](dev-notes/kb-entry.md)
- [第三章需求规范](.scratch/ch03/spec.md)
- [第三章实现计划](.scratch/ch03/plan.md)
- [第三章开发记录](dev-notes/ch03.md)
- [领域术语](GLOSSARY.md)
- [知识库存储决策](docs/adr/0001-mysql-authoritative-milvus-vectors.md)
- [历史对话来源决策](docs/adr/0002-mine-human-agent-history-only.md)
- [第二章需求规范](.scratch/ch02/spec.md)
- [第二章实现计划](.scratch/ch02/plan.md)
- [第二章开发记录](dev-notes/ch02.md)
- [第一章需求规范](.scratch/ch01/spec.md)
- [第一章聊天页需求规范](.scratch/ch01-web/spec.md)
- [第一章聊天页实现计划](.scratch/ch01-web/plan.md)
- [第一章开发记录](dev-notes/ch01.md)

## 第九章：观测与数据飞轮

后台入口是 `/admin`，知识缺口审核在 `/review`，意图用量、评估趋势和置信度校准在 `/observability`。现有 `/kb` 和 `/rag-eval` 继续使用。规格见 [Issue #30](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/30)，轮次证据与发布边界见 [ADR 0008](docs/adr/0008-observability-and-flywheel.md)。

已有环境先更新依赖并迁移数据库，再重启现有单个应用进程：

```bash
uv sync
uv run alembic upgrade head
```

### 启动自部署 Langfuse

```bash
make langfuse-up
```

没有 Make 时，执行以下原生命令：

```bash
uv run python -m scripts.langfuse_setup
docker compose --env-file .env.langfuse -p mewhelp-langfuse -f docker-compose.langfuse.yml up -d --wait
```

命令首次生成被 Git 忽略的 `.env.langfuse`，权限为仅当前用户可读写，包含独立数据库密码、初始化管理员和项目凭证；已有文件保持不变。Langfuse 使用官方 v3 的独立六服务栈，避免读取客服的 `DATABASE_URL`，也不占用 Milvus 的端口。首次需要下载镜像。

打开 `http://127.0.0.1:3000`，使用 `.env.langfuse` 中 `LF_LANGFUSE_INIT_USER_EMAIL` 和 `LF_LANGFUSE_INIT_USER_PASSWORD` 登录。把 `LF_LANGFUSE_INIT_PROJECT_PUBLIC_KEY`、`LF_LANGFUSE_INIT_PROJECT_SECRET_KEY` 分别填入客服 `.env` 的 `LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY`，再设置 `LANGFUSE_BASE_URL=http://127.0.0.1:3000`，重启客服。三项未填齐时跳过观测，不影响聊天。

会话分组使用会话 ID，每轮可展开节点、实际提示词、生成、工具、检索和重排。Jev 的独立 HTTP 调用补充为 generation 记录；上游没有提供用量的调用不伪造 token。`make langfuse-down` 停止容器并保留数据卷，等价于 `docker compose --env-file .env.langfuse -p mewhelp-langfuse -f docker-compose.langfuse.yml stop`。

### 收集问题与人工发布

证据闸拦下的问题标 `retrieval_low_conf`，充分性自评不通过标 `self_check`，顾客点 👎 标 `user_feedback`，统一写入 `low_confidence_questions`。问题池的原有入口列仍叫 `entry_point`。成功轮另存有限数量的召回快照，旧回答反馈按稳定轮次取回证据；没检索用 NULL，检索为空用空列表。👍 只记日志。

```bash
make flywheel
# 指定批量上限
uv run python -m scripts.ch09 flywheel --limit 100
```

批处理一次模型调用完成标准化、查重和示例答案，默认取最近 200 个缺口作候选，覆盖待审、通过和驳回三种状态。命中只增加次数，不改变原审核决定。失败条目下一轮重试，不重复计数。

示例答案按顾客口吻写成可直接核准的草稿。模型参考入池原因、当轮召回快照，以及按原话检索的当前知识；缺的事实写成【待核实：……】，审核时填上即可。知识互相矛盾时，答案末尾会列出冲突。

知识库更新后，旧缺口的示例答案可以重写。在 `/review` 点「重写建议答案」，或运行下面的命令。它只改待审且未开始发布的条目，每条调用一次真实模型：

```bash
uv run python -m scripts.ch09 refresh-suggestions --limit 100
```

在 `/review` 按出现次数查看缺口，展开原话与当轮知识块，判断知识真缺还是漏召回。通过前编辑核准答案；同步写入知识材料并向量化成功后才显示通过。服务故障会保留待审状态，使用同一核准答案重试；已经开始发布的答案会固定下来，不能在重试中换答或驳回，避免留下其他版本的可检索知识。示例答案不会自动发布。审核接口沿用本项目本机后台的访问边界。

### 生成报表与定期运行

下列校准、飞轮和完整评估会调用真实模型，运行前应取得费用授权。页面对评估及校准另有确认提示。

```bash
make cost-report
uv run python -m scripts.ch09 cost-report --days 7
make calibrate-confidence
make eval-flywheel
# 仅在知识、标注、模型、配置与实现均未变化时续跑原轮次
uv run python -m scripts.ch09 eval-flywheel --resume RUN_ID
# 直接运行真实样例；该脚本不解析命令行参数，传 --help 也会执行
uv run python -m scripts.validate_flywheel
```

成本账从 Langfuse 读取请求的意图元数据，统计总 token、单均和占比，跳过非聊天工作负载；本章不计算金额。上游的总量可能包含缓存或推理用量，不强制等于展示的输入加输出。报表写入 `data/ch09/reports/`，观测页读取相同 JSON。

置信度按四项信号加权：Top1 精排分 ×0.5、有效证据数 ÷3（最多算 3 条）×0.2、Top1 与 Top2 的分差 ×0.2、命中关键条款 ×0.1，权重定义在 `app/flywheel/confidence.py`。校准使用当前 pet300-v2，按 `should_refuse` 区分可答与应拒答；每五题留一题验证，其余选阈值，不按分桶名猜标签。输出推荐阈值、分布和完整扫描；回填 `EVIDENCE_CONFIDENCE_THRESHOLD` 后重启才生效。清空该项可回退旧分数闸；`EVIDENCE_SELFCHECK=true` 控制生成前充分性自评。知识、模型或标注变化后重新校准，页面会比较报告推荐值与在用值。

评估复用 pet300 的四策略检索与混合重排生成，完整成功的一轮才写 `eval_runs`，保存 Recall@5、Recall@10、MRR、忠实度、拒答通过率及有效样本数。失败和暂停轮留在原评估报告，不伪装成成功趋势点。趋势直接读表，并链接既有评估运行。旧评估报告不重写。

定期运行采用系统 cron；先在项目目录执行 `mkdir -p log`，再把下面的项目目录和 uv 路径替换成本机实际值后配置。默认不会自动安装 cron，也不引入进程内调度器。

```cron
# 每半小时处理问题池
*/30 * * * * cd /absolute/path/MewHelp-ai-customer-service && /absolute/path/uv run python -m scripts.ch09 flywheel >> log/flywheel.log 2>&1
# 每日凌晨3点评估，数据库记录触发方式为“定时”
0 3 * * * cd /absolute/path/MewHelp-ai-customer-service && /absolute/path/uv run python -m scripts.ch09 eval-flywheel --triggered-by 定时 >> log/eval-flywheel.log 2>&1
```

网页只允许启动固定作业名，不能传入任意 shell 命令。脚本使用文件锁阻止同类批次重入。新建本地闭环验收可运行 `uv run python -m scripts.acceptance_ch09 --live`，使用独立 SQLite、Milvus 集合与知识目录，保留验收材料，不改正式知识。
