# 模型正文生成过程中发送，删除生成后检查

2026-10-30，[Issue #39](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/39) 把聊天正文改为在模型生成过程中发送，并删除生成后的引用校验、退款正文规则、重复追问检查与售后正文事实核对。生成前的证据闸、证据自评、退款资格核对和动作过滤保持不变。

## 背景

旧实现 `app/agent/react.py::agent_llm` 先聚合完整模型响应，再检查引用、退款正文、重复追问和售后事实，最后按 32 字符发送 `token`；前端 `Typewriter` 再按每 17 毫秒一个字符播放。整段生成和生成后检查都结束之前，页面收不到任何正文。本机真实模型的政策问题记录为首段 9.575 秒、末段 9.577 秒、349 个字符。

参考项目 `app/graph/nodes.py::main_agent` 使用流式模型，`app/graph/runtime.py::_stream_events` 转发该节点的正文，工具回合前言也会显示。本项目已有唯一聊天图、节点主动发送的 `custom` 事件通道、生成前证据闸、结构化证据自评、退款资格核对和动作过滤；把正文改为生成中发送可以去掉生成后的整段等待，同时保留这些生成前约束。

## 决策

### 生成过程中发送正文

`app/agent/react.py::agent_llm` 在 `bound.astream(messages)` 循环内读取 `chunk.text` 并发送 `token`，同时继续完整聚合响应，用于工具调用判断、usage 累计和消息保存。主力 Agent 每次模型调用的正文都在生成过程中成为 `token`，包括工具回合前言；分类 JSON、工具参数、reasoning 内容和其他非文本内容块不进入 `token`。

每次模型调用仅暂存开头的空白字符；首次收到包含有效正文的分片时，将空白与正文一起发送，随后按分片原样发送。完全为空或只有空白的响应不发送 Agent `token`；没有工具调用时沿用 `agent_empty_answer`。生成结束后使用与分片相同的正文提取规则构造本次消息正文，`.strip()` 只用于空白判断，不改变已经发送的原文。仅含空白且有工具调用的响应保存空字符串正文。正文与工具调用、usage、消息 ID 等元数据分别保存，工具参数和 reasoning 元数据不混入正文。

工具回合保留已经发送的正文和实际工具调用，工具节点继续消费聚合后的调用信息。达到最后一步仍请求工具时不执行该请求；已经显示的正文保存为普通 assistant 文本消息，避免产生没有执行结果的工具调用记录，再进入固定兜底。

无工具的最终响应保留工单号补充和 `_demo_product_note`。后缀用独立变量累计新增内容，只补发一次；对应消息的 `content` 与 `final_answer` 同时保存“原始正文 + 后缀”，整段正文不重复发送。`final_answer` 继续表示最终收敛回答或固定兜底；各个工具回合的前言分别保存在本轮对应的 assistant 消息中，不合并进 `final_answer`。`order_not_found` 早退路径继续使用 `_token_chunks`。

### 正文与来源顺序

知识与退款出口：

1. 发送 `session`，执行当前出口所需的订单查询、检索、证据闸及自评。
2. 证据放行后发送 `progress_start`；有已经确定的来源时，在首个 Agent `token` 前发送 `sources`。
3. 模型生成期间持续发送正文 `token`；模型流结束后发送对应 `progress_end`。
4. 有工具调用时进入工具执行与下一次 Agent 步骤。工单工具遵循确认流程。
5. 最后一次模型调用结束后补发必要的工单号或演示说明后缀；完成消息审计与现有轮末处理，再发送 `actions`、`done`。没有动作时省略 `actions`。

业务数据出口中，工具前言可以早于 `query_faq` 结果和 `sources`。成功执行 `query_faq` 后，来源按当前去重规则累积，编号保持稳定；在随后首次发送 Agent 正文前公布最新的完整来源集合。前端用最新完整集合更新本轮来源，不把来源事件解释为一个新回答，后续引用按钮使用最终集合。本轮尚无来源时，应用规则要求涉及政策的知识事实先调用 `query_faq`，并禁止沿用历史回答里的 `[编号]`：新轮次不继承上一轮来源，沿用的编号在页面上没有对应来源。

### 暂停、恢复与终止规则

`interrupt` 是本次连接的终止事件，本次连接不再发送 `token`、`actions` 或 `done`。前端收到后在独立元素显示订单选择或工单确认提示，并忽略该连接后续到达的正文；连接结束后冲刷已经收到的正文，再关闭渲染队列，正文和来源保留。

发送 `interrupt` 前，运行时公布尚未发送且已经确定的来源。恢复接口从当前暂停状态恢复来源，保证恢复后首段正文使用的来源已经公布；新轮次不继承上一轮来源。恢复连接再次发送 `session`，继续原轮次；暂停前的正文不重新发送。已有预览确认 ID、订单归属核对和防重复执行规则继续生效。同一轮暂停与恢复继续使用原消息气泡，已经发送的正文和来源保留，恢复后继续追加。

`error` 是本次连接的终止事件，不发送 `done`；前端保留已经收到的正文，冲刷队列后显示错误。检查点清理与从 MySQL 已提交历史恢复的规则沿用现有实现。

空回答、步数上限等受控失败继续进入固定兜底，兜底正文追加到已经显示的工具前言后。尚未公布的来源按现有固定兜底规则清空，已经公布的来源保留给此前显示的正文。断开连接后关闭该次请求的动画帧和队列，不再向消息写入文字；前端忽略终止事件之后到达的 `token`。

### 前端按动画帧显示

`app/web/app.js` 用按帧缓冲类替换 `Typewriter`。`push` 累积文字，只安排一个待执行的 `requestAnimationFrame`；每帧一次性 `appendData`，并按现有跟随滚动状态决定是否滚动，继续由现有 Markdown 渲染逻辑展示。`drain` 取消待执行帧并立即冲刷全部队列；关闭方法取消帧、清理队列与光标状态。暂停和错误路径先执行 `drain`，再关闭队列，保留收到的正文；取消请求和离开消息时终止写入。

来源集合和原始正文保存在 assistant 消息对象中，贯穿该轮的多次 `streamReply`。每次连接的 `paused`、`completed`、`streamError` 独立初始化，消息内容与来源按轮次保留。`select_order` 和 `confirm_ticket` 的提示使用独立状态元素，保留订单卡片及工单预览；`prepareResume` 清除暂停提示、恢复等待状态，保留正文和来源。`token` 处理器在该连接已经暂停、完成或报错后忽略后续正文。`complete` 在最终连接的 `drain` 后执行一次，使用本轮累积来源建立引用按钮，再展示动作与反馈；暂停期间不展示最终动作或反馈。流式 Markdown 更新期间仍显示普通引用编号。减少动态效果偏好下同样按帧合并，不播放逐字动画。

### 统一保存与消息审计

`app/agent/workflow.py` 中成功轮保存的每条 assistant 正文遵循相同的正文提取规则。审计判空或判断是否已有最终消息时比较去除首尾空白后的值，实际保存保留原始正文，避免额外补写最终回答。审计成功轮次的正文一致性以本轮全部 assistant 正文依序拼接为标准：应等于该轮各次连接收到的所有 `token.content` 依序拼接。未完成或审计失败轮次仍按现有成功历史规则恢复，不把页面残留片段记为成功回答。暂停提示、进度标签、错误提示和按钮文案独立显示，不计入正文。

### 删除生成后检查

删除生成后的引用校验、引用修复和相应失败分支，退款正文规则、重复追问规则及其受控重写，对生成正文调用 `review_refund_claims`、事实修复和二次核对，以及生成完成后对整段正文调用 `_token_chunks` 的发送循环。trace 字段 `refund_claim_review` 不再产生；`app/agent/workflow.py::fallback_reply` 删除不再产生的 `agent_invalid_claim` 分支。

失去调用方的常量、正则和辅助函数一并删除：`CITATION_REPAIR_PROMPT`、`CITATION_PATTERN`、`OFF_TOPIC_REFUND_CLAIM`、`TRANSPORT_PATH_OVERCLAIM`、`LOGISTICS_FAILURE_OVERCLAIM`、`MISSING_PARTS_QUERY`、`MISSING_PARTS_EXCHANGE_CLAIM`、`MISSING_PARTS_CONDITION`、`MISSING_PARTS_VERIFY`、`ACCESSORY_QUERY`、`HUMAN_FOLLOWUP_CLAIM`、`HUMAN_TRANSFER_OFFER`、`TICKET_BUTTON_MENTION`、`_assertive_condition_clauses`、`_text_confirms_missing_parts_conditions`、`_missing_parts_conditions_confirmed`、`_human_action_conflicts`、`_refund_answer_conflicts`、`_refund_action_unavailable`、`_repeats_known_product_question`、`_knowledge_citations_are_valid`。

保留 `_refund_action_blocked`、`_has_action`、`_logistics_query_failed` 和 `UNAVAILABLE_REFUND_INSTRUCTION`，后三项仍用于生成前上下文处理。生成前证据闸、`check_sufficient`、`verified_refund_eligibility`、资格核对调用的 `review_refund_claims`、`build_refund_case` 与 `app/flywheel/selfcheck.py` 继续生效。工具注册、动态绑定、退款动作过滤、`merge_action_suggestions` 和 `project_actions` 保持不变，`PRODUCTS` 的现有引用关系保留。提示词继续要求知识事实引用本轮来源；程序不因漏引或乱引改写、丢弃回答。

`EVIDENCE_SELFCHECK=true` 时继续按现有资格状态和退款条件过滤退款表单；关闭时保留原有模型判断入口。工单仍须顾客明确提出并确认预览后创建。

## 备选方案

- **保留整段生成后的检查，只缩短分片长度**：首段仍要等完整生成和生成后检查结束，首字延迟不变，否决。
- **生成时缓存正文，检查通过后一次性发送**：与删除检查前的行为相同，页面在检查结束前收不到正文，否决。
- **检查失败后追加更正或要求顾客忽略上文**：已经发送的正文无法撤回，追加更正会与前文冲突，顾客难以判断哪一版有效，否决。
- **直接转发 LangGraph 的 `stream_mode="messages"`**：分类 JSON、工具参数和 reasoning 会泄漏到页面，工具回合正文和节点重复文本难以控制；继续使用节点主动发送的白名单 `custom` 事件，否决直接转发。
- **前端逐 token 触发 Markdown 重绘**：长回答会产生大量布局计算和滚动更新；按动画帧合并保留流式观感，否决逐 token 重绘。
- **把生成后检查全部移到生成前**：引用是否出现、退款正文是否包含无依据事实都取决于模型输出，生成前无法检查；只保留生成前可执行的证据闸、自评和资格核对。

## 后果

- 模型可能输出无引用、错误引用、无依据事实、重复追问或不可用操作指引，正文直接展示；生成前检查和现有动作过滤继续按各自配置生效。
- 已经发送的正文无法撤回。生成异常、审计失败或达到步数上限后，页面按对应终止规则保留正文，追加错误或固定兜底。
- 删除生成后调用会改变模型用量与等待时间，实际改善以新验收记录为准；检索、自评、资格核对与模型思考仍会影响首段出现时间。
- 成功轮审计逐条保存每次模型调用的正文，工具回合前言与最终回答分别成条；页面在最终 `done` 后显示引用按钮、动作和反馈，暂停期间不显示。
- 来源事件改为完整累积集合，可以在工具前言之后出现；前端以最后一次完整集合更新本轮来源，暂停恢复不改变编号。
- 页面在部分正文到达后取消请求、上游错误、审计失败或断线时保留已经显示的正文，分别按取消、错误或固定兜底规则结束，不补发整段回答。
