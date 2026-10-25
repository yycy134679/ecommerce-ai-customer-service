# 正式分流器：指代消解、八类意图和退款售后子流程

第六章把第五章的占位分流器换成正式版：指代消解用模型补全问题，意图识别改为八类加置信度，退款退货和售后进入一条确定性子流程。缺订单号时，图用 LangGraph `interrupt` 暂停，等顾客在订单卡片里点选后继续。本决策取代 [ADR 0004](0004-workflow-react-agent.md) 中“指代消解透传”“七类到四个出口”“分类失败落业务数据出口”三条，并给检查点规则加一个暂停态。

## 背景

第五章的指代消解原样透传，「它能退吗」这种追问只能靠分类模型和 Agent 自己读历史。七类意图没有兜底类，拿不准的怪问题会被硬塞进业务意图。退款退货走知识出口、售后走业务数据出口，Agent 要自己决定先查订单还是先查政策，也可能凭记忆回答能不能退。

## 决策

### 节点顺序

```text
prepare_turn → coreference → classify_intent
  → 知识类（商品咨询）：knowledge_retrieval → evidence_gate → agent / fallback
  → 业务数据类（物流、订单）：agent
  → 退款售后（退款退货、售后）：fetch_order → retrieve_policy → evidence_gate → agent / fallback
  → 投诉：complaint
  → 固定话术（闲聊、其他）：script_reply
  → trace → audit → END
```

八类意图到五个出口的映射写死在代码里，模型不能新增出口。`script_reply` 按意图选文案：闲聊引回售后服务，「其他」请顾客说具体些。它和证据不足时的 `fallback` 是两个节点。

### 指代消解与改写合一

`coreference` 用一次结构化模型调用，输入本轮原话、近期对话和近期订单查询结果里的订单号，输出三个字段：

- `resolved_query`：不依赖上下文也能看懂的完整问题，同时把口语归一成标准问法。原话已完整、指代已明确时原样返回。
- `order_id`：程序只接受在本轮原话、近期对话或近期订单结果里出现过的订单号，其他值丢弃。
- `about_specific_order`：这句话是否在问某一单具体订单。

模型调用失败时，`resolved_query` 取原话，另外两个字段为空，trace 记录原因。之后的分类和检索都使用 `resolved_query`；审计和低置信度问题池仍保存顾客原话。

### 八类意图

分类提示词由四部分组成：八类选择题和每类边界、强制 JSON `{intent, confidence}`、边界样例，以及「其他」兜底。解析失败、超时或越界输出一律归「其他」，不再落业务数据出口。`confidence` 写入状态和 trace，本章不用它改判。

意图分类由 `INTENT_BACKEND` 选择，默认 `chat`。聊天后端由 `INTENT_MODEL` 配置模型名，默认复用聊天模型。`INTENT_SMALL_MODEL`、`INTENT_MODE`、`INTENT_CONF_THRESHOLD` 只作为成本降级的配置种子：`INTENT_MODE` 只接受 `accuracy`，填 `cost` 时启动报错，因为“小模型判、低置信度再用大模型重判一次”还没有实现。

2026-10-25 的 [Jev 接入决策（#20）](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/20) 扩展分类模型接入方式：`jev` 后端通过 OpenRouter Decisions 接口接收完整问题和受限近期对话，用一个 `Choice` 问题在八类中单选。两种后端复用相同分类边界、统一分类结果和 Workflow 节点；原有聊天模型注入继续可用，模型仍只在集中工厂构造。

Jev 使用独立的 `JEV_API_KEY`、`JEV_BASE_URL` 和固定版本 `JEV_MODEL`，不接管指代消解、扩写或主力 Agent。程序校验类别、置信度和概率分布，再按原映射确定出口。五秒超时、调用或解析失败沿用“其他”兜底，不增加重试或模型复判。Jev 置信度来自概率计算，与聊天模型自报分数分开解读；首版仍只记录，不按阈值改判。trace 保存分类后端、模型、概率、耗时和可获得的费用，返回的 token 用量累加一次。离线验收覆盖协议与聊天行为，中文效果需另行授权真实模型评估。

### 退款售后子流程

1. `fetch_order`：问题不针对具体订单时跳过取单，例如「退货政策是什么」。针对具体订单且已有订单号时直接取单；缺订单号时，先只读地列出当前顾客的演示订单，再调用 `interrupt({"type": "select_order", "orders": [...]})`。顾客点选后，图从本节点开头重跑，`interrupt` 返回所选订单号，再调用 `query_order`。订单查询以一对工具调用和工具结果写入消息，后续轮次的指代消解能读到它。
2. `retrieve_policy`：用 `resolved_query` 和订单状态扩写出三条侧重点不同的查询（强制 JSON，只有 `queries` 字段），再加上 `resolved_query` 本身，共四条，各自召回。结果按知识块 ID 去重合并，最后用 `resolved_query` 统一重排。扩写只在这一步做，知识库只存一份原文；商品咨询仍走第五章的单次查询理解。扩写失败时只用 `resolved_query` 检索，并在 trace 里记录。
3. `evidence_gate`：沿用 ADR 0004 的策略分数规则和低置信度问题池。退款售后路径跳过范围判断，按召回结果和策略分数过闸。
4. `agent`：只绑 `query_logistics` 和 `suggest_actions`，订单数据和带编号的政策证据作为受控上下文注入。Agent 判断退款资格、办理步骤或相应售后处理方式，知识事实的引用规则与知识出口相同。订单状态不能代替签收日期或商品完好事实，缺少这些条件时说明条件或追问。能退时，Agent 用 `suggest_actions` 建议 `refund_form`，表单里的订单号由状态提供，模型不能填。

### 订单选择器暂停态

图在 `fetch_order` 暂停时，本轮既没失败也没成功：运行时保留检查点，不写审计，SSE 发出 `interrupt` 事件后正常结束请求，不发 `done`。图内的 `type` 字段由运行时投影为公开事件的 `kind`：`{kind:"select_order", orders:[{order_id, product_name, sku, amount, status}]}`。

非流式 `run_turn` 返回 `turn_status="paused"` 和 `interrupt`，不要求最终回答或审计成功。恢复入口 `resume_turn` 与普通流共用事件映射、会话锁和清理规则，不重复执行本轮的准备、指代消解和分类。

- 顾客点选订单：前端调用 `POST /api/actions/resume`，运行时先在同会话锁内确认暂停态，没有暂停态时在发送 SSE 响应头前返回 HTTP 409。有暂停态时，用 `Command(resume=order_id)` 继续同一张图；`fetch_order` 校验选择属于本次列表后才查单。恢复流沿用普通轮次的 SSE 事件，成功后把原问题、订单查询和回答一起审计到 MySQL。
- 暂停期间顾客改发别的话：运行时放弃这个暂停，把原问题和“请选择要办理的订单”提示写入 MySQL 审计，删除检查点，再从 MySQL 重建历史，按新消息开始一轮。
- 非法选择、恢复异常或未完成时客户端断开：删除检查点，原问题不进入审计；连接仍可写时发送 `error`。正常发完 `interrupt` 后结束请求属于暂停，不按断开失败处理。

### 退款单复用工单

退款单写入 `tickets`：`ticket_type` 取诉求类型「退货退款」，新增可空的 `order_id` 列，退款原因和补充说明写进 `description`。只有顾客提交退款表单、调用 `POST /api/actions/create-refund` 时才写库。退款原因从固定类目中选择：不想要了（七天无理由）、质量问题、尺码或规格不合适、与描述不符、发错货、少件漏件、其他。

## 备选方案

- **两轮制订单选择器**：本轮结束，点选后作为新一轮带订单号重入。它不改检查点规则，但本章教程以演示 LangGraph 的人在环中能力为目标，否决。
- **新建退款单表**：退款单与工单的处理方式相同，单独建表会多一套端点和查询，否决。
- **另建 `submit_refund` 工具**：Agent 已通过 `suggest_actions` 提交动作，加一个动作类型即可，否决。
- **低置信度改判「其他」**：本章先收集置信度分布，再决定阈值，暂不做。
- **扩写后每条查询都跑一次查询理解**：会多三次模型调用，归一工作已由指代消解完成，否决。

## 后果

- 每轮多一次指代消解调用；退款售后还多一次扩写调用和三次召回。这些模型调用的 token 都计入本轮 `token_usage`。
- 检查点多了暂停态：暂停中的会话保留检查点，直到顾客点选或改发消息。ADR 0004“失败即删检查点”的规则只对未暂停的轮次成立。
- `tickets.order_id` 需要一次 Alembic 迁移；旧工单的这一列为空。
- 演示订单列表按顾客 ID 确定生成，订单详情仍由 `query_order` 生成，两者口径一致。
