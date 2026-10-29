# Qwen3.8-Flash 使用 medium，工具定义由注册中心提供

2026-10-28，[Issue #35](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/35) 的退款与换码验收中，本项目的 `qwen3.8-flash` 在 `LLM_REASONING_EFFORT=none` 时多次编造不存在的工具，包括 `query_refund_eligibility`、`query_refund_policy`、`query_refund_status` 和 `lookup_policy`。它还在只问退款材料或所选商品待确认时查询保修，并在退款资格未确认、按钮未显示时要求顾客点击“申请退款”，提及未实现的系统校验。明确工具名单和补充提示词后仍出现这些行为，见[真实验收记录](../../dev-notes/evidence-check.md)。

2026-10-28 验收时，本机使用 `qwen3.8-flash`，思考强度采用 `medium`。模型工厂发送 `reasoning_effort=medium`；关闭思考时发送 `enable_thinking=false`。[千问思考模式](https://platform.qianwenai.com/docs/developer-guides/text-generation/thinking)和 [Chat API 参数](https://platform.qianwenai.com/docs/api-reference/chat/openai-chat)说明了对应开关与强度。

历史对比固定两题的首次决策输入与完整工具名单，每题每档各调用两次，不执行所选工具。该轮提示词还重复列出了可用工具：`none` 的 4 次中有 3 次选错工具，分别为不存在的退款资格工具、无关物流和无关保修；另一次正文根据待发货状态声称符合退款条件。`medium` 的 4 次均直接回答，没有工具调用，返回的思考 token 数为 93、257、188、57。这组小样本支持采用 `medium`；其中一次原始回答仍指引点击未显示的退款按钮，正文检查继续保留。原始结果与输入条件见验收记录的“同一输入的思考强度对比”。

开启思考后，首次退款复测的指代消解超过原有 5 秒预算，超时回退后跳过选单。因此增加独立的 `COREFERENCE_TIMEOUT_SECONDS`，默认仍为 5 秒，本机设为 30 秒；意图分类和 Jev 的原有超时不变。`LLM_REASONING_EFFORT` 继续由聊天、意图聊天模型和后台摘要共用，开启思考会增加等待和 token 消耗。

后续调整：生产和真实流程评估的指代消解继续使用相同的聊天模型名称和服务，但固定关闭思考，不再跟随 `LLM_REASONING_EFFORT`。Qwen 模型发送 `enable_thinking=false`；其他上游发送 DeepSeek 兼容的 `thinking.type=disabled`，需要上游支持该字段。主力 Agent、意图聊天分类、退款售后查询扩写和后台摘要继续使用 `LLM_REASONING_EFFORT`。独立超时 `COREFERENCE_TIMEOUT_SECONDS` 及默认 5 秒不变，上文的本机 30 秒验收配置保留。意图评估和 `compare_intents` 的流程评估仍使用 5 秒指代超时，不读取生产可配置值；历史运行与报告保持原样。

指代消解先检查原话是否省略了近期对话中的商品型号或话题，再判断是否需要原样保留；口语明确表达退款等售后诉求但缺少检索词时，补充对应业务词。历史没有明确依据或多个对象无法确定时不猜测，订单号来源校验及调用失败回退继续沿用 [ADR 0005](0005-intent-routing-refund-flow.md#指代消解与改写合一)。

2026-10-28 用 `qwen3.8-flash`、`json_mode` 和生产上下文窗口，按 30 秒超时串行运行第六章 60 题。两轮均关闭指代消解思考，分别在提示词调整前后各运行一次：请求均为 60/60 成功，有指代标注的 33 题从 29/33 提升到 33/33；平均耗时从 1.15 秒到 1.11 秒，输入 token 总数从 34,759 增至 41,299。修改前一题因“快递”被改为“物流”未通过关键词判分。两轮结果按标注中的关键词、订单字段和原话保留要求计算；本次没有同条件的开启思考对照。逐题结果和运行脚本保存在本机[修改前报告](../../data/intent-eval/coreference-04q1ks9q/summary.json)与[修改后报告](../../data/intent-eval/coreference-stmccfue/README.md)，`data/` 不纳入 Git。

工具接入沿用 [ADR 0007](0007-dynamic-tools-and-ticket-confirmation.md)：每次从注册中心动态发现工具，经出口权限筛选后用 `bind_tools` 传递工具定义；模型自行决定是否调用、调用哪个工具。提示词只保留业务规则，订单待确认时先说明通用政策并确认订单。

证据自评只判断证据与订单事实是否充分，工具选择由 Agent 根据绑定的工具定义决定。新增 MCP 工具通过注册中心与权限规则接入，提示词和自评结构不维护工具名单。此前按固定工具名筛选查询、让自评决定工具名单及强制 `tool_choice=none` 的方案已撤回；这些做法把工具选择与具体工具名耦合，新工具若需同样筛选，还要维护额外名单。

证据自评开启时，退款资格未确认或所选订单待确认都会移除退款表单建议，`suggest_actions` 回传给模型的动作与前端保留的动作一致。最终正文命中不可用退款按钮指引或系统校验检查时，沿用引用修复路径受控重写一次；仍不合格时兜底，错误正文不发送给顾客。顾客明确要求建工单仍须预览确认，关闭证据自评时保留原入口。

证据闸、范围判断、引用校验和顾客确认继续负责各自的检查。模型能力与思考配置的改善依据同一输入下的工具选择和完整链路结果评估，验收数据保存为新运行，原报告保留。

恢复动态工具方式后，使用 `medium` 的退款选单与商品不一致换码真实复测通过，两轮 Agent 均直接回答，没有无关工具调用。当前结果见[验收记录](../../dev-notes/evidence-check.md#当前实现与验收)；此前的报告保留为历史证据。
