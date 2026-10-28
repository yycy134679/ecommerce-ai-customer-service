# 意图与查询理解标注集

当前分类器使用九类意图。默认评估文件仍为第六章的 `ch06-intents.jsonl`，共 60 条，覆盖原八类、指代、口语归一、订单号来源、意图漂移和退款售后扩写；第八章新增四条人工样例在 `ch08-intents.jsonl`。第五章的 `ch05-intents.jsonl` 保留 42 条历史标注，旧数据和报告不改写。

先检查数据或演练指标，再调用真实模型：

```bash
uv run python -m scripts.evaluate_intents
uv run python -m scripts.evaluate_intents --dry-run
# 取得模型调用授权后运行；每次使用新的输出路径
uv run python -m scripts.evaluate_intents --live --output .scratch/ch06-acceptance/intents-live-new.json
```

脚本复用生产指代消解、分类和扩写，不运行 Agent、不写会话审计、不调用生成裁判。`--live` 根据 `INTENT_BACKEND` 使用生产分类器：默认 `chat` 沿用聊天配置和 `INTENT_MODEL`，`jev`、`jev_scope` 使用独立 `JEV_*` 配置，后者在范围不明时用原意图模型复判；指代消解和扩写继续使用聊天模型，其中指代消解固定关闭思考，扩写沿用 `LLM_REASONING_EFFORT`。本脚本的指代消解使用 5 秒超时，不读取生产 `COREFERENCE_TIMEOUT_SECONDS`。`--dataset` 可指定历史数据集。

`--live` 先发送一次“你好”的分类请求，复用生产模型工厂、结构化输出方式和分类超时。连接、协议、超时或解析失败时立即停止，不执行标注集，退出码为 1；终端提示失败原因。使用 `--json` 或 `--output` 时，失败报告包含 `status="preflight_failed"` 和 `error`，不生成准确率等评估指标。请检查当前后端的服务、模型名和凭证；聊天后端还需检查 `STRUCTURED_OUTPUT_METHOD`。修正后用新的报告路径重试。`jev_scope` 探测中若 Jev 主判失败，即使原模型复判成功也会停止，避免把降级结果当成 Jev 可用。

探测成功后才评估标注集，探测本身不计入指标。默认数据检查和 `--dry-run` 不做真实探测，也不会构造 Jev 分类器。已有输出文件在探测前就会被拒绝覆盖；整批分类均失败时，仍以 `status="failed"` 和退出码 1 返回。

Jev 离线接入测试使用模拟 HTTP 响应，运行 `uv run pytest -q tests/test_jev_intent.py tests/test_jev_integration.py`。它验证真实适配器、固定出口、失败兜底、退款暂停恢复和评估入口；中文分类准确率、真实耗时与费用需授权后另开真实运行。

## 标注字段

- `id`、`text`、`label`：唯一编号、顾客原话和九类中的一个标签。
- `history`：本轮之前的对话，只允许 `user` 和 `assistant`；无历史时为空数组。
- `note`：分类依据。
- `resolved_contains`、`resolved_forbidden`：完整问题必须包含、不得新增的要点；不要求同义句逐字相等。
- `preserve_original`：问题已完整，应原样保留。
- `order_id`、`about_specific_order`：期望的订单号和是否针对具体订单。显式 `order_id: null` 表示不应关联订单；省略字段则不计此项。
- `expand`、`order_data`：是否检查三条扩写，以及扩写时可用的订单事实。

`drift-01` 至 `drift-03` 构成完整的“物流 → 退款 → 物流”对话，每条带本轮之前的历史。退款扩写样例同时检查结构化输出是否恰好三条。

## 当前九类边界

- **物流**：快递进度、轨迹、签收和运输时效；订单号只用于定位包裹。
- **订单**：订单状态、金额、商品明细和收货信息，不处理已购商品故障。
- **商品咨询**：规格、库存、兼容性和使用维护。
- **退款退货**：退货资格、运费、退款到账和申请材料。
- **售后**：已购商品的换货、维修、破损和缺件补发。
- **投诉**：主诉求是追责、升级或赔偿；夹带订单号也按投诉处理。明确要求建工单或人工跟进时归“人工”。
- **闲聊**：问候、致谢和身份寒暄。
- **人工**：明确要求建工单、转人工或人工跟进，优先于售后或投诉；分类不代表已执行。
- **其他**：无关、含糊或无法判断的请求。第六章将旧数据中的天气闲聊改标为“其他”，原文件不变。

## 怎样读指标

第六章真实结果和未命中样例见[开发记录](../../dev-notes/ch06.md#真实模型评估)。

报告包含意图准确率、JSON 可解析率、“其他”召回率、指代补全正确率和扩写恰好三条的比例，并保留每例输出、混淆矩阵和失败原因。

保留 `json_parse_rate` 字段；它统计有效结构化分类结果的比例，Jev 后端统计通过类别、置信度和概率校验的决策。每例新增 `classification_diagnostics`，记录后端、请求与实际模型、类别概率、分类耗时（毫秒）及服务返回的费用（美元）；`jev_scope` 还记录范围概率、原候选、最终置信度来源、复判模型和主判错误。Jev 置信度与聊天模型自报分数需要分开分析，不直接沿用阈值。

分类异常虽然最终回复“其他”，评估仍记为调用或解析失败，不算正确召回“其他”。指代补全指标只统计有相关标注的题目；扩写指标只统计 `expand=true` 的题目。假模型演练只检查流程和指标计算。

## 原分类器与 Jev 配对测评

100 题固定输入、三轮配对调用和 20 题指代流程测评见 [Jev 对比测评](jev-comparison.md)。默认运行 `uv run python -m scripts.compare_intents` 只检查数据；`--live` 需要真实调用授权，并要求使用新的输出目录。流程测评的指代消解同样固定关闭思考，超时为 5 秒，不读取生产 `COREFERENCE_TIMEOUT_SECONDS`。

低置信度复判和独立服务范围判断的 32 题单轮实验见 [Jev 方案验证](jev-guards.md)。实验阶段保留旧默认；后续 `jev_scope` 正式接入与本机切换见 [接入记录](../../dev-notes/jev-scope.md)。

## 第八章人工意图

`ch08-intents.jsonl` 新增四条“人工”标注，覆盖明确建工单、问题加建单、转人工与人工跟进。与第六章历史集分别运行；原标注、旧报告与快照保持原样。九类定义由正式分类模块提供，三个分类后端共用。

```bash
uv run python -m scripts.evaluate_intents --dataset evaluations/intents/ch08-intents.jsonl
uv run python -m scripts.evaluate_intents --dataset evaluations/intents/ch08-intents.jsonl --dry-run
# 取得授权后运行，每次更换输出路径
uv run python -m scripts.evaluate_intents --dataset evaluations/intents/ch08-intents.jsonl --live --output data/intent-eval/ch08-new.json
```

新增评估使用新的输出目录。2026-10-26 的[真实模型验收](../../dev-notes/ch08-live-20261026.md)中，四条新增人工样例全部判对；原八类未在本次重新跑完整真实评估。后续真实运行仍需单独授权。

整条物流与工单流程使用 `uv run python -m scripts.acceptance_ch08 --live` 验收。它会调用现有真实模型和 MCP，在当前数据库留下验收会话及工单，并将报告和独立检查点保存到新的 `data/ch08-acceptance/` 子目录；运行前须获授权。
