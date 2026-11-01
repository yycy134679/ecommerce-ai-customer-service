# API 参考

[返回项目首页](../README.md) · [运行指南](运行指南.md) · [评估与验收](评估与验收.md)

启动应用后可访问 [交互式 API 文档](http://127.0.0.1:8000/docs)。下面补充聊天事件、暂停恢复、顾客确认和数据表约定。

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
| `progress_start` | `{id, label}`，知识检索或 Agent 步骤开始 |
| `progress_end` | `{id, ok, result}`，对应步骤结束；模型异常时可能只有 `progress_start`，随后直接 `error` |
| `token` | 模型生成中持续发送的正文分片，固定兜底也使用该事件；包含工具回合前言；分类 JSON、工具参数和 reasoning 内容不进入 |
| `tool_start` | `{id, name, label, args}`，工具开始执行 |
| `tool_end` | `{id, name, ok, attempts, status}`；`attempts` 为执行次数，统一工具节点的 `status` 为成功、失败、超时、校验拦下或权限拒绝；订单前置节点不携带 `status` |
| `sources` | `{sources: [{citation, id, answer, section_path, category, url, ...}]}`，完整累积来源集合。知识或退款政策来源在证据闸放行后、首个 Agent `token` 前发送；业务出口成功的 `query_faq` 来源在查询完成后、随后首个 Agent `token` 前发送，可以晚于工具回合前言；暂停前补发已确定但尚未公布的来源 |
| `actions` | `{items: [...]}`，按 `refund_form`、`transfer_human`、`create_ticket` 排序；退款动作另带 `order_id`。`refund_form` 只在退款售后出口、证据自检结果为完整或部分、退款资格已确认、不需要再确认订单且退款判定允许时出现；其他情况从最终动作和 `suggest_actions` 结果中一并过滤。事件在全部正文与消息审计之后发送，没有动作时省略 |
| `interrupt` | 订单选择为 `{kind:"select_order", orders:[...]}`；工单确认为 `{kind:"confirm_ticket", tool_call_id, confirmation_id, preview:{ticket_type, description}}`。这是本次连接的终止事件，之前可补发已确定的来源；之后不再发送 `token`、`actions` 或 `done` |
| `done` | 本轮消息审计写入成功后发送，携带 `{turn_id:"稳定轮次标识"}`，用于后续反馈 |
| `error` | 模型或数据库等未受控异常，是本次连接的终止事件；不发送 `done`，之前已经发送的正文保留；清理该会话检查点，恢复以 MySQL 已提交历史为准 |

`message` 为空、超过 8000 字或超过单轮 token 上限时返回 422；`session_id` 长度为 1–128。传不存在的 `session_id` 时，以该 ID 新建会话。

知识、退款政策与退款售后回答在证据闸通过和生成前自检后，退款售后在自评开启时还须完成资格核对，随后随模型生成持续发送正文；工具回合的前言也属于正文。分类 JSON、工具参数和 reasoning 内容不进入 `token`。提示词要求知识事实使用本轮来源编号，程序不在生成后校验引用、重写退款正文、检查重复追问或核对售后事实；漏引、乱引或无依据内容会随正文直接显示。`sources` 采用完整累积集合，在首个使用该来源的 Agent 正文前公布；业务出口调用 `query_faq` 时，结果同样带本轮编号，后续查询保持已有编号不变。`GET /knowledge/chunks/{id}` 返回当前知识块 JSON，`GET /knowledge/chunks/{id}/view` 显示原文页面；知识块删除后返回 404。点击回答中的引用编号，会在编号附近展示来源浮层，内容为回答时随响应携带的原文。再次点击该编号、点击浮层外、点击“关闭”或按 Esc 可收起；滚动对话、调整窗口或开始新对话也会收起。浮层内可滚动长原文，并通过“打开原文知识块”查看原文页面。

一轮正常事件的相对顺序是：`session` 先发；知识或退款政策出口的 `sources` 在证据检查放行后、首个 Agent `token` 前发出；业务出口的 `sources` 在 `query_faq` 成功后、使用该来源的后续 Agent 正文前发出，工具回合前言可以早于查询结果和来源；`progress_start`、`progress_end` 和工具事件随实际执行插入，可重复出现；Agent 模型生成期间持续发送 `token`，工具回合前言也进入正文；`actions` 只来自最终 State，放在全部正文与消息审计之后；`done` 最后。没有对应内容时不发该事件。分类 JSON、工具参数和 reasoning 内容不会进入 `token`。

`interrupt` 与 `error` 都是本次连接的终止事件，终止后不再发送 `token`、`actions` 或 `done`。暂停连接在 `interrupt` 前公布已经确定但尚未发送的来源；错误连接保留此前已经发送的正文，前端冲刷显示队列后展示错误。

### 检查点与失败清理

同一会话的普通请求与恢复请求共用一把锁，不同会话可以并行。订单选择或工单预览暂停时都保留检查点、不写本轮消息审计，恢复成功后再提交原问题、工具调用记录和回答。

暂停时改发新消息：订单选择记录原问题和“请选择要办理的订单”；工单预览记录取消提示，并将待确认调用以“权限拒绝”写入工具审计。之后删除旧检查点，从 MySQL 重建历史；旧卡片不能继续恢复。

成功轮在最后的 `audit` 节点把用户消息、各次 assistant 正文和 assistant 消息上的工具调用参数一次提交到 MySQL，之后才发送 `actions` 与 `done`。本条成功轮写入 MySQL 的 assistant 正文依序拼接，等于该轮各次连接收到的全部 `token.content` 依序拼接；工具回合前言分别保存在对应的 assistant 消息中，`final_answer` 是最终收敛回答或固定兜底。工具结果只留在完整检查点中，不回灌历史时作为新消息原样发送。Agent 空回答、达到步数上限、证据检查失败或工具路径失败时，系统改用固定兜底完成本轮，兜底正文追加在已经显示的工具前言之后；尚未公布的来源清空，已经公布的来源保留给此前显示的正文，照常审计。

未受控异常、取消或未完成时客户端断开会触发该会话的 SQLite 检查点清理；正常发完 `interrupt` 后结束请求会保留暂停态。消息审计提交前出错时，本轮不保存部分消息；已经提交的成功记录保留。下一轮缺少检查点时，系统从 MySQL 已提交历史与分层锚点恢复；只有工具调用、没有工具结果的消息会转成文字标识。

有检查点后，检查点保留完整历史。每次调模型前另按层 1、层 2、层 3 和滑窗预算拼一份精简上下文，裁剪结果不写回检查点。旧会话没有分层锚点时退化为单层原文加 token 裁剪。

检查点文件只适合当前单进程本机运行。保留该文件并继续使用相同 `session_id`，应用重启后可续接会话；刷新聊天页后，侧栏会从 MySQL 列出已存会话，可点选继续。聊天检查点与评估结果分开保存，评估续跑使用 `RAG_EVAL_DIR` 中的快照。

### 对话工具参数

Agent 按当前注册快照和出口规则绑定工具。知识出口不绑定 `query_faq`，退款售后出口不重复绑定订单、商品与知识查询；`create_ticket` 只在业务数据出口可用，执行仍须顾客明确要求和前端确认。

| 工具 | 入参 | 返回与约束 |
| --- | --- | --- |
| `query_order` | `order_id` | 订单状态、商品、金额和 `tracking_no`；`shipping_city` 当前未填充；状态为待付款、已付款、已发货或已签收，待付款和已付款订单的 `tracking_no` 为空；只允许查询当前演示顾客名下订单，陌生订单按权限拒绝返回“没有找到您的这笔订单” |
| `query_logistics`（物流 MCP） | `tracking_no` | 状态、当前位置和轨迹；`TRK` 单号另返回承运商和预计送达，`SF` 单号返回 `carrier_code`，承运商名称和预计送达为空；订单号不能替代物流单号，传订单号会在参数校验阶段被拒绝 |
| `query_product` | `product_id` 或 `product_name`，至少提供一个；同时提供时按名称查询 | 演示价格、库存与包装规格 `spec`；`product_name` 支持商品名称和 MH- 型号；包装规格不能替代型号技术参数，技术参数与使用维护使用知识证据 |
| `query_faq` | `keyword`、可选 `category` | 业务数据出口的常见问题工具；成功结果会按知识块 ID 去重并映射为 `sources`；知识和退款售后出口不绑定，由强制检索代替 |
| `query_warranty`（售后 MCP） | 顾客提供、选定或已查询确认的 `order_id` | 按订单号生成的独立演示在保状态和保修期限，不读取真实保修或工单记录；具体政策以知识证据为准 |
| `query_return_status`（售后 MCP） | 顾客提供、选定或已查询确认的 `order_id` | 按订单号生成的独立演示进度，不读取退款或工单记录；`REFUNDED` 不表示真实退款成功，`NONE` 不表示顾客未提交申请 |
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

没有待恢复操作、操作类型不匹配、确认标识过期或跨会话使用时，返回 HTTP 409。所选订单不属于本次列表时，流返回 `error` 并清理检查点，原问题不写消息审计。恢复连接再次发送 `session`，先发当前步骤的工具和进度事件，从暂停状态带回本轮来源，并在首个 Agent 正文前重新公布；新轮次从本轮来源开始，不继承上一轮来源。暂停前的正文不重新发送，随后继续 `token`、可选 `actions` 和 `done`。`tool_end` 只带执行状态，不重复结果正文。同一轮暂停与恢复沿用同一消息气泡，已经显示的正文和来源保留。重复恢复不能再次创建工单。取消的工具结果为权限拒绝，主力 Agent 回复取消。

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

请求体 `{"text": "售后描述"}`，返回 `order_id`、`request_type`、`expected_solution`。`request_type` 固定为：退货退款、仅退款、换货、补发、维修、投诉、咨询、其他。文本不能为空白且最长 8000 字，否则返回 422；模型输出不符合约定格式时返回 502。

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
| `POST /api/observability/jobs/{name}` | 白名单 `cost-report`、`eval-flywheel`、`calibrate-confidence`、`flywheel`、`refresh-suggestions`；`eval-flywheel`、`calibrate-confidence`、`refresh-suggestions` 须传 `{confirmed:true}`，受理返回 202 |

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

手工材料请求体为 `{"title","content_type","content"}`：标题 1–100 字且不能为空白；`content_type` 为 `faq`、`policy` 或 `manual`，默认 `manual`；正文不能为空白。请求层正文上限为 4 MiB 字符，存储层再按 UTF-8 字节限制 1 MiB。上传接口使用 multipart 的 `file` 字段，只接受 `.md` 和 `.txt`、UTF-8 编码且不超过 1 MiB 的文件；文件头可写 `content_type: spec`。检索问题 1–2000 字。

材料文件不存在返回 404；内容不合约定返回 422；已有向量化任务运行时保存或重试返回 409；材料已保存但知识块入库失败返回 500，可按提示重试入库；检索时嵌入服务或向量库不可用返回 503。`POST /api/kb/vectorize` 受理返回 202。

### RAG 评估的版本与裁判结果

| 方法与路径 | 作用 |
| --- | --- |
| `GET /api/rag-eval/dataset` | 当前题集、标注解析数、冲突数、模型与并发配置 |
| `GET /api/rag-eval/runs` | 历史运行列表 |
| `POST /api/rag-eval/runs` | 创建运行；请求支持 `mode`、`ids`、`buckets`，受理返回 202 |
| `GET /api/rag-eval/runs/{run_id}` | 运行详情、分桶汇总和逐题结果 |
| `GET /api/rag-eval/runs/{run_id}/progress` | 运行进度，裁剪逐题字段和题集快照 |
| `POST /api/rag-eval/runs/{run_id}/stop` | 请求停止；当前组合结束后进入已停止 |
| `POST /api/rag-eval/runs/{run_id}/resume` | 按同一快照续跑，受理返回 202 |
| `GET /api/rag-eval/runs/{run_id}/report` | 汇总、分桶和报告结构 |
| `GET /api/rag-eval/runs/{run_id}/export?format=json` | 导出逐题答案、证据、裁判和人工结论；`format=markdown` 导出报告与台账 |
| `GET /api/rag-eval/runs/{run_id}/cases/{case_id}` | 单题详情和各策略结果 |
| `GET /api/rag-eval/ledger?run_id=...` | 编造个案台账，`status` 支持 `pending`、`confirmed`、`false_positive`、`uncertain`、`all`，`page` 分页 |
| `GET /api/rag-eval/runs/{run_id}/ledger/{case_id}/{strategy}` | 个案详情、裁判陈述和证据 |
| `PUT /api/rag-eval/runs/{run_id}/ledger/{case_id}/{strategy}/claims/{claim_index}` | 保存单条人工结论和可选备注 |

创建运行和续跑受理返回 202；停止请求返回受理提示，当前组合结束后停止，运行状态通过详情或进度接口查询。运行、题目或个案不存在返回 404；有运行正在进行等冲突返回 409；题集、模式、标注或导出格式不合约定返回 422；导出仅支持 `json` 和 `markdown`。

`GET /api/rag-eval/runs/{run_id}` 返回总体 `summary`、分桶 `buckets` 和逐题原始 `results`；`GET /api/rag-eval/runs/{run_id}/progress` 沿用汇总，但裁剪逐题字段。某策略混用裁判版本时，对应汇总设 `mixed_versions:true`，答案覆盖、完整回答、忠实度、可答误拒和拒答通过率均为 `null`，有效样本数为 0；检索指标与原始分数继续保留。

`GET /api/rag-eval/runs/{run_id}/report` 的 `quality` 提供 `rubric_versions`、`rubric_label`、`rubric_definition` 和 `mixed_versions`。没有完成结果时取运行快照的裁判版本，有结果时取各结果保存的版本。`GET /api/rag-eval/runs/{run_id}/export` 导出原始答案、证据和裁判记录，旧记录不按当前规则重算。

v4 的 `judgment` 保留 `refused`、`refusal_reason`、`statement_reviews`，并增加 `core_reviews` 与 `core_abstained`。每项核心事项含 `id`、`question_quote`、`status`、`answer_quotes`、`reason`；`status` 为 `answered`、`unknown` 或 `unaddressed`。`refused` 表示整份答案是否拒答，`core_abstained` 表示实际所问事项是否全部明确未知，两者分别保存。完整评分规则与复评命令见[评估与验收](评估与验收.md#怎样读生成指标)。

## 数据表

| 表 | 内容 |
| --- | --- |
| `knowledge_chunks` | 知识块原文、分类、问法、答案、章节路径、关键条款标记、前后块指针和向量化状态 |
| `qa_extraction_staging` | 历史对话抽取的暂存问答，按批次记录抽取、保留或丢弃状态 |
| `conversations` | 会话壳：会话 ID、用户、处理状态、最近梗概投影、摘要覆盖锚点和层 1 起点锚点 |
| `messages` | 消息流水：新轮只写 user 和 assistant 正文，以及 assistant 消息上的工具调用参数；工具结果留在检查点；种子数据和旧演示历史中可能出现 tool 行 |
| `conversation_summaries` | 只追加的会话梗概段：会话、段号、起止消息 ID、内容和创建时间 |
| `tool_audit_logs` | 调用所属会话、tool_call_id、工具名、来源与 MCP Server、参数、500 字结果摘要、状态、错误、重试次数、耗时和时间；无外键，写入失败不影响执行 |
| `tickets` | 工单号、关联会话、可空的 `order_id`、问题描述、类型、状态、创建时间；退款工单保存订单号 |
| `low_confidence_questions` | 原话、会话、入池入口、原因、时间，及 `retrieved_chunks` 召回快照、`matched_review_id` 归并落点、`turn_id`；同入口同轮不重复入池 |
| `turn_evidence` | 成功轮的稳定 ID、用户问题、最终回答、召回快照、意图和客服消息 ID；用于旧轮反馈，独立于检查点 |
| `review_queue` | 标准化问题、示例答案、出现次数、审核状态（待审／通过／驳回）和核准答案；一行一个去重缺口 |
| `eval_runs` | 完整成功的全量端到端评估轮次的触发方式、题数、指标 JSON 和完成时间；网页及评估作业完成后自动写入，指标包含有效样本数及版本信息 |

原 `faq` 表在迁移 `0004` 中退役，常见问题改写为知识文档。表结构由 Alembic 管理；`python -m app.db.seed` 可重复执行，不会重复插入演示数据。

LangGraph 检查点不在 MySQL 表里，单独存放在 `CHECKPOINT_PATH` 指向的 SQLite 文件。它保存完整运行时 State，包括检查点内的工具结果；MySQL 的 `messages` 只保存用户正文、客服正文和 assistant 消息上的工具调用参数。成功轮的历史原文和分层锚点仍以 MySQL 为准。
