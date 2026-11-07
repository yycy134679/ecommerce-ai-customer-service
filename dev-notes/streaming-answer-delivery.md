# 聊天回答生成中直接发送

关联 [Issue #39](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/39)，决策见 [ADR 0010](../docs/adr/0010-streaming-answer-delivery.md)。

主力 Agent 的模型正文在生成过程中发送，工具回合前言进入正文；生成后的引用校验、退款正文规则、重复追问检查和售后正文事实核对已经删除。生成前的证据闸、证据自评、退款资格核对、退款条件状态和动作过滤保持不变。

## 实现

- `app/agent/react.py::agent_llm` 使用 `bound.astream(messages)`：循环内读取 `chunk.text` 发送 `token`，同时聚合完整响应用于工具调用判断、usage 累计和消息保存。开头空白随首段有效正文发送；纯空白响应不发送正文，没有工具调用时进入 `agent_empty_answer`。
- 工具回合保留已经发送的前言和实际工具调用；达到最后一步仍请求工具时不执行调用，已经显示的正文保存为普通 assistant 文本消息后进入固定兜底。
- 无工具最终响应保留工单号和演示说明后缀，后缀只发送一次；消息 `content` 与 `final_answer` 保存“原始正文 + 后缀”，工具回合前言分别成条。
- `app/agent/workflow.py` 的审计保留原始首尾空白，去除首尾空白只用于判空和最终消息比较；`agent_invalid_claim` 兜底分支随生成后事实核对一起删除。
- `app/agent/runtime.py` 在 Agent 正文前公布待发送来源；暂停返回前公布已经确定的来源，恢复轮从暂停状态带入来源，在后续正文前重新公布。业务出口的工具前言可以早于 `query_faq` 来源。
- `app/web/app.js` 用按动画帧合并的缓冲替换逐字打字机：每帧一次 `appendData`，暂停和错误时冲刷，终止后关闭队列并忽略后续正文。来源和原始正文保存在本轮 assistant 消息对象中，暂停恢复共用同一气泡，暂停提示使用独立元素。`app/web/styles.css` 增加 `.message-prompt`。
- `tests/browser/streaming.cjs` 覆盖按帧合并、暂停恢复、终止事件后忽略正文和减少动态效果；离线测试覆盖工具前言、来源顺序、审计、后缀、步数上限、空回答、部分正文后错误和客户端断开。

## 删除的生成后检查

删除引用校验与修复、退款正文规则、重复追问规则、生成后 `review_refund_claims` 事实核对与重写，以及生成完成后的 `_token_chunks` 发送循环。`refund_claim_review` trace 字段不再产生。保留生成前证据闸、`check_sufficient`、`verified_refund_eligibility`、资格核对调用的 `review_refund_claims`、`build_refund_case`、退款动作过滤、动态工具绑定和 `project_actions`。

## 离线验证

2026-10-30 在当前工作区运行：

| 命令 | 结果 |
| --- | --- |
| `uv run python -m compileall -q app scripts tests` | 通过 |
| `uv run pytest -q` | 805 项通过，30.95 秒 |
| `NODE_PATH=data/browser-tools/node_modules node --test --test-concurrency=1 tests/browser/*.cjs` | 15 项通过，55.64 秒 |
| `git diff --check` | 通过 |

离线测试使用假模型和人工 SSE，覆盖事件顺序、工具前言、来源公布、暂停恢复、审计一致性、后缀唯一性、退款动作条件和页面终止规则，不作为真实模型流式生成的证据。

## 代码审查

2026-10-30 用 `open-code-review` 审查工作区的 6 个源码与测试文件，提出 2 条 medium，均已修复：

- `app/web/app.js` 的跟随滚动原先在 Markdown 重绘之前执行，使用的是旧容器高度。改为在重绘函数末尾按最新高度滚动，并新增 `tests/browser/streaming.cjs` 的跟随滚动用例。
- `tests/browser/streaming.cjs` 在断言失败时可能等待未结束的 SSE 连接。关闭测试服务前先断开连接，清理不再挂起。

## 取消清理修复

真实验收发现：客户端在收到首段正文后断开时，未完成轮的检查点没有被删除。原因是 FastAPI 的 SSE 生产任务在请求退出时被取消，`_stream_graph` 的 `finally` 在已取消的任务里等待检查点删除，删除没有完成。

`app/agent/runtime.py` 新增 `_discard_thread_despite_cancel`：取消到达后继续等待删除任务结束，再让取消继续向上传播。普通轮次和恢复轮次的准备阶段同样使用该方法。`tests/test_graph_sse.py` 新增 `test_cancelled_stream_removes_unfinished_checkpoint`，在消费任务取消后断言检查点为空、审计为空。修复后真实断开场景的检查点为 0 行、业务审计为 0 行。

## 真实模型验收

2026-10-30 获用户授权后执行。隔离业务库与检查点，使用真实模型、实际 MySQL 知识块（复制 52 行）和实际检索服务；运行目录为 `data/streaming-answer-delivery/20261030-212329/`（仓库已忽略）。

配置：`deepseek-flash`，思考强度 `low`，意图后端 `chat`，`EVIDENCE_SELFCHECK=true`，证据阈值 `0.14005528638760248`，检索 `hybrid_rerank`，Langfuse 关闭，服务端口 18039，错误注入标记 `[FAULT_AFTER_TEXT]`。计时在真实 `bind_tools(...).astream` 处记录并原样传递分片，时间使用本机毫秒时间戳；页面计时使用 Playwright 记录 DOM 变化。

| 验收项 | 结果 |
| --- | --- |
| 知识问题在模型流结束前显示有效正文，且随后仍有正文分片 | 通过。页面首段正文在模型首片后 10 毫秒出现，早于模型流结束 1.030 秒；其后模型仍产生 235 个正文分片。客户端政策测量首段 8.992 秒，模型结束 10.172 秒。 |
| 物流工具前言先于工具执行，FAQ 来源在查询完成后、使用来源的正文前公布 | 通过（物流轮如实记录无模型前言）。页面“正在处理查订单请求…”出现在完成态之前；“正在处理查物流请求…”同样先于完成态。模型前言另用实际产生前言的运行验证。`query_faq` 工具结束后才公布 3 条来源，使用来源的正文在来源之后；暂停前公布来源，恢复后重新公布再发送正文。 |
| 退款在生成前证据检查和资格核对之后开始发送，动作晚于全部正文 | 通过（本场景按规则无退款动作）。恢复轮开始后 8.180 秒完成检索、证据闸与资格核对，32.940 秒才开始 Agent 模型，34.789 秒发送首段正文；正文结束到 `done` 相隔 10.5 毫秒，期间没有模型调用。另一个业务轮的实际动作事件位于全部正文之后、`done` 之前。 |
| 工单预览取消后保留正文与来源，恢复不重复前言，审计正文与 `final_answer` 一致 | 通过。暂停前 73 字正文与 3 条来源保留，恢复先重发来源再发送正文；全轮前言只出现 1 次；审计的 3 条 assistant 正文拼接为 339 字，与两次连接的全部 `token` 拼接完全相等；最终 `AIMessage.content` 等于 `final_answer`。页面暂停保留 76 字正文，取消后最终正文以该段开头且只出现 1 次。 |
| 部分正文后取消、服务错误时的正文保留与检查点清理 | 通过。真实连接收到首段正文后关闭：检查点 0 行、审计 0 行。服务错误场景先发送正文“我们的”再发送 `error`，没有 `done` 和动作，检查点与审计均为 0 行；页面先显示正文，415 毫秒后显示错误，正文保留且没有反馈按钮。 |
| `data/stream_latency_measure.py` 补充模型分片、客户端和页面时间记录，并保存新对照结果 | 通过。脚本新增 `--model-timing`、`--output`、`--only-current`，结果写入 `latency-compare.jsonl`。政策问题：模型首片 8.990 秒、末片 10.139 秒、结束 10.172 秒；客户端首段 8.992 秒、末段 10.140 秒、`done` 10.190 秒；257 个分片、392 字。问候为固定回复：2.149 秒、1 个分片、36 字，没有模型区间。 |

历史政策记录为首段 9.575 秒、末段 9.577 秒、349 个字符，来自原有测量。本次政策回答为 392 字，历史回答为 349 字，两者长度不同，总耗时差异不能全部归因于发送方式；模型生成区间与客户端接收区间的接近程度才对应发送方式的改变。

页面检查同时记录：首段正文出现时发送按钮已禁用、反馈按钮尚未出现；三类真实轮次均在 `done` 之后出现反馈按钮。页面知识轮次从点击到首段正文 7.611 秒，模型首片 7.601 秒，页面显示比模型首片晚约 10 毫秒。

记录文件：`model_timing.jsonl`（模型调用与分片）、`server-run1.log`、`server-run2.log`、`server.log`（服务日志）、`client_runs*.json`（各场景事件与审计）、`page_timing*.json`（页面 DOM 时间）、`latency-compare.jsonl`（政策与问候对照）、`report.json` 与 `report.md`（判定与说明）。隔离服务与脚本 `serve.py`、`scenarios.py`、`rerun.py`、`ticket_probe.py`、`browser_timing.cjs`、`analyze.py` 同目录保存。

限制与未覆盖项：

- 物流轮没有产生模型前言，该路径用另一实际产生前言的工单轮验证；物流工具前言本身由工具事件先于执行保证，页面在完成态之前显示。
- 订单 6001 为已付款未发货，退款资格没有确认，按当前规则没有退款动作；动作晚于正文的规则用另一个产生实际动作的业务轮验证。
- 页面上的客户端取消没有通过页面按钮触发；真实 HTTP 断开、检查点清理和终止规则分别由本次客户端场景与离线浏览器测试覆盖。
- 问候是固定回复，只验证原有行为，没有模型生成区间。
- 错误注入只在验收服务中生效，不进入应用代码。

## 未完成项

- [Issue #39](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/39#issuecomment-6524508450) 已写入验收结果并关闭。
- 真实模型用量与等待时间的变化仍只在单次运行中记录，后续模型或提示词变化后需要重新运行。
