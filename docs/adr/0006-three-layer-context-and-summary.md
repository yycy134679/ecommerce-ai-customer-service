# 三层上下文用数据库锚点渐进压缩

> 第八章新增的 `tool_audit_logs` 独立保存每次工具结果摘要，见 [ADR 0007](0007-dynamic-tools-and-ticket-confirmation.md)。本决策中“不存工具结果”只适用于消息流水 `messages`；完整返回仍留在检查点，三层上下文规则继续有效。

## 背景

只按固定 token 数从尾部裁剪历史时，长会话会直接丢掉早期订单号、商品和诉求；没有装满预算时又浪费窗口。检查点适合保留完整 ReAct State，但每次把它整份发给模型会让输入持续增长，工具结果也会占用大量窗口。模型调用需要一份可重复、可观察且不破坏工具消息配对的精简上下文。

## 决策

### 从模型窗口倒推历史预算

启动时按模型名查上下文窗口，`MODEL_CONTEXT_WINDOW` 非 0 时直接使用配置。历史滑窗先扣除 system、证据、输出、安全余量、当前轮峰值和摘要注入空间，再按目标轮数计算，并乘层 1 比例。两个预算如下：

```text
fixed    = SYSTEM_PROMPT_TOKENS + RERANK_TOP_K × EVIDENCE_TOKENS_PER_CHUNK
           + SUMMARY_INJECT_SEGMENTS × SUMMARY_TOKENS_PER_SEGMENT
           + MAX_OUTPUT_TOKENS + BUDGET_SAFETY_MARGIN
peak     = MAX_USER_INPUT_TOKENS
           + MAX_AGENT_STEPS × (TOOL_RESULT_MAX_TOKENS + AGENT_STEP_AI_TOKENS)
per_turn = MAX_USER_INPUT_TOKENS + MAX_OUTPUT_TOKENS
           + MAX_AGENT_STEPS × LAYER2_TOOL_KEEP_TOKENS
room     = window - fixed - peak
sliding  = min(CONTEXT_BUDGET_TURNS × per_turn, room)
层 1 预算 = sliding × LAYER1_RATIO
层 2 预算 = sliding × (1 - LAYER1_RATIO)
```

滑窗装不下一轮的稳态占用时，应用启动并报警「上下文预算不足」及差额，便于运维立即修正配置。`CONTEXT_WINDOW_MAX_TOKENS` 可手动封顶滑窗，供故障回滚；旧的 `HISTORY_MAX_TOKENS` 只保留读取，不再参与新预算。

### 两个锚点划分三层

`conversations.summary_upto_msg_id` 和 `layer1_from_msg_id` 都是 MySQL `messages.id`，只能向后移动：

```text
MySQL id <= summary_upto_msg_id                 层 3：已生成梗概
summary_upto_msg_id < id <= layer1_from_msg_id  层 2：规则截短
MySQL id > layer1_from_msg_id                    层 1：原文保留
```

层边界只能落在用户消息之前，一轮的用户消息、工具调用和回答始终同层。成功轮的审计会在会话锁内一次完成，因此这一轮的消息 ID 连续。锚点缺失或旧检查点找不到 `db-` 消息 ID 时退化为单层原文加 token 裁剪，旧会话仍可使用。

### 检查点保留全量，模型输入即时拼接

`ConversationState.messages` 继续用 `add_messages`，检查点永不删历史。上下文模块在每次模型调用前按锚点读取或切出：层 2 规则截短，层 1 保留原文，层 3 使用最近几段梗概。层 1 降级按预算一次移动到位；边界在两次降级之间不动，从而保持相邻轮次的历史前缀逐字节稳定。

退款售后还在检查点按订单保存政策条件、订单事实及顾客陈述。顾客更正条件时更新对应订单的状态，其他订单的状态单独保留；判断退款资格时重新使用本轮订单和知识。检查点无法恢复时，消息流水不包含工具结果，须重新查询订单并确认缺少的条件。

主力 Agent 的模型输入固定为一条不变的 system、历史和当前轮材料。本轮完整问题、订单与检索证据放在当前用户消息之后的一条非 system 数据消息里，和最近几段梗概一起注入。梗概不能单独成为 system 消息，因为兼容接口会把 system 合并上提，破坏稳定前缀和工具定义的位置。

指代消解和意图分类共用摘要行及同一滑窗的最后 6 条对话。它们在闲聊、投诉等不进 Agent 的轮次也会记录实际输入，便于跨滑窗指代排障。

意图评估、原项目指代与扩写评估和分类器配对评估传入同一份运行配置，使用生产的历史窗口和指代超时。评估样例不含摘要时按普通历史消息构造窗口；旧报告按当时配置解读。

### 工具结果不进入 MySQL 消息流水

成功轮审计写入用户原话、客服正文，以及 assistant 消息上的工具调用名称和参数。工具结果只留在 State 与检查点；从 MySQL 重建旧历史时，带调用的 assistant 消息转成文字标识或移除 `tool_calls`，避免产生没有配对工具结果的非法消息。新的工具结果在回灌模型前按 `TOOL_RESULT_MAX_TOKENS` 截断。

这个决定缩小 ADR 0004 中“成功轮把工具调用和回答一次写库”的范围。消息原文仍以 MySQL 为准，但工具结果不再承担业务审计或历史原文职责。

### 轮末结算与后台逐段摘要

回复发送且审计成功后，运行时先结算层 1。层 1 超预算时只移动锚点，记录 `层1 降级 X→Y`。随后量层 2，超过预算且当前会话没有摘要任务时，用进程内后台任务按 `summary_upto_msg_id < id <= layer1_from_msg_id` 读取 user/assistant 消息。

摘要模型只输出严格 JSON `{"summary": "..."}`，只保留对话中出现过的事实与诉求，不保留寒暄。解析通过后，一个事务追加 `conversation_summaries` 一段、刷新会话的最近几段投影，并推进 `summary_upto_msg_id`。旧段不重写；后续摘要把旧梗概作为背景，只产出新段。

摘要任务不阻塞回复。同会话已有任务时记录 skipped；异常或非法 JSON 记录 failed，不重试、不移动锚点，下一轮条件仍满足时自然重来。`AgentRuntime.wait_for_summaries()` 供测试等待后台任务；应用关闭时取消未完成任务，下一轮自然重新触发。

### 持久化与可观察性

迁移 `0007` 在 `conversations` 增加 `summary`、`summary_upto_msg_id`、`layer1_from_msg_id`，并新增只追加的 `conversation_summaries` 表。消息原文、三层锚点和摘要段共同支持侧栏回载与继续聊天；检查点只保存运行时 State。

控制台日志保持不变，同时写到 `log/app.log`。`model_ctx` 记录每次 Agent 模型调用的摘要、滑窗消息与 token，`history_ctx` 记录指代与分类共用历史；`summary trigger/start/done/skipped/failed` 记录后台摘要边界、段号、覆盖范围和耗时。日志不写密钥。

## 备选方案

- **只调小 `HISTORY_MAX_TOKENS`**：仍会无差别丢弃最早事实，也无法解释固定开销和工具结果占用，否决。
- **把精简上下文写回检查点**：会丢失原文和工具配对，检查点也很难恢复，否决。
- **每次重写一段总摘要**：同一事实会反复有损压缩，旧结论不稳定，否决。
- **把摘要作为 system 消息注入**：兼容接口会上移并合并 system，破坏缓存前缀，否决。
- **同步等待摘要完成再结束回复**：会让顾客承担模型延迟，摘要失败也影响已成功的一轮，否决。
- **将摘要或锚点放入前端或 SQLite**：会失去数据库事务、侧栏回载和唯一事实源，否决。

## 后果

- 旧会话无锚点时仍能聊天，但无法立即使用三层压缩，需要后续成功轮逐步建立结算状态。
- 摘要会带来额外模型费用。默认窗口、目标轮数和预算配置足够时，二十轮内不应触发降级；验收级联必须整组修改演示配置，不能只缩小窗口。
- 工具结果不落 MySQL 后，调试某次工具返回要查 `model_ctx` 或检查点；消息流水只保留调用名和参数。
- 摘要段只追加会让摘要表随长会话增长。模型只注入最近若干段，旧段保留供审计，不无限增加每次输入。
- 后台任务存在进程内。本项目仍按单进程运行；多实例需要改成共享任务与检查点服务。
- 摘要晚一轮生效，且失败不会补偿。下一轮重新判断条件和读取最新锚点。
