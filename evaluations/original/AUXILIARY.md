# 原项目辅助评估样例

这里接入原项目的五组辅助样例：知识抽取、历史对话挖知识、独立召回、工具选择和摘要。入口只有一个：

```bash
uv run python -m scripts.evaluate_original_auxiliary
```

默认是数据检查，只读 `evaluations/original/` 下的 JSON，不读取 `.env`、不构造模型、不连接数据库、不联网。

## 三档运行方式

### 1. 数据检查

```bash
uv run python -m scripts.evaluate_original_auxiliary
uv run python -m scripts.evaluate_original_auxiliary --json
```

检查题数、重复 ID、字段类型和已知口径差异。报告中的“不可比”是定义差异，不是模型失败。

### 2. 离线假模型演练

```bash
uv run python -m scripts.evaluate_original_auxiliary --mode fake
uv run python -m scripts.evaluate_original_auxiliary --mode fake --tasks extract summary --json
```

用固定假模型调用当前生产函数，跑通五个评估器。结果只证明流程能执行，不代表任何模型的真实效果。

### 3. 真实调用

真实模式必须用 `--tasks` 明确指定范围，且需要事先取得模型调用授权。下面每条命令都会产生费用或写入本机服务数据：

```bash
# 走运行中的 /aftersales/extract；需要应用和 LLM_* 配置
uv run python -m scripts.evaluate_original_auxiliary \
  --mode live --tasks extract --base-url http://127.0.0.1:8000

# 直接调用当前挖知识批次函数；使用 LLM_*，不写数据库
uv run python -m scripts.evaluate_original_auxiliary --mode live --tasks mining

# 当前 dense 检索；需要 MySQL、Milvus 和嵌入服务
uv run python -m scripts.evaluate_original_auxiliary --mode live --tasks retrieval

# 走 /chat/stream；需要应用、MCP 物流服务和知识库
uv run python -m scripts.evaluate_original_auxiliary \
  --mode live --tasks tools --base-url http://127.0.0.1:8000

# 使用 SUMMARY_*（空项回退 LLM_*）
uv run python -m scripts.evaluate_original_auxiliary --mode live --tasks summary
```

真实工具选择会新建会话并写会话、消息和工具审计；弱证据还可能写低置信度问题池。工具评估每次只跑 3 条可比样例，不可比的 5 条直接跳过。工具请求默认超时 180 秒，可用 `--timeout` 调整。

真实调用的入口和参数：

| 评估项 | 当前入口 | 需要的配置或服务 |
| --- | --- | --- |
| `extract` | `POST {base_url}/aftersales/extract` | 应用已启动；应用侧 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` |
| `mining` | `app.knowledge.mine._extract_batch` | `LLM_*`；只读样例，不写数据库 |
| `retrieval` | `KnowledgeBase(..., strategy="dense")` | `DATABASE_URL`、`MILVUS_URI`、`MILVUS_COLLECTION`、`EMBEDDING_*`；只读 |
| `tools` | `POST {base_url}/chat/stream` | 应用、MySQL、知识库和 MCP 物流服务；`LLM_*` |
| `summary` | `app.model.build_summary_model` | `SUMMARY_*`，空项回退 `LLM_*` |

`base_url` 默认是 `http://127.0.0.1:8000`，用 `--base-url` 改。`extract` 的 HTTP 超时固定 120 秒，`tools` 用 `--timeout`，默认 180 秒。

报告用新路径保存，不覆盖已有文件：

```bash
uv run python -m scripts.evaluate_original_auxiliary \
  --mode live --tasks mining summary \
  --output "data/original-aux-eval/$(date +%Y%m%d-%H%M%S).json"
```

## 数据来源

| 评估项 | 样例文件 | 原项目来源 |
| --- | --- | --- |
| 知识抽取 | `extract_samples.json` | `scripts/eval_extract.py`、`tests/data/extract_samples.json` |
| 历史对话挖知识 | `mining_samples.json` | `scripts/eval_mining.py`、`tests/data/mining_samples.json` |
| 独立召回 | `retrieval_samples.json` | `scripts/eval_retrieval.py`、`tests/data/retrieval_samples.json` |
| 工具选择 | `tool_selection_samples.json` | `scripts/eval_agent.py` 的内联样例 |
| 摘要 | `summary_samples.json` | `scripts/eval_ch07.py` 的三组内联样例 |

前三个文件和原项目样例内容一致。后两个文件只把原脚本里的内联样例转成 JSON，问题、对话、期望值未改。

## 原口径与当前实现的差异

### 知识抽取

原脚本比较 `order_id` 和 `request_type` 两项。原项目枚举是 `退款/换货/维修/投诉/其他`；当前枚举是 `退货退款/仅退款/换货/补发/维修/投诉/咨询/其他`。其中“退款”拆成了“退货退款”和“仅退款”，并新增了“补发”和“咨询”。

第一题原标签“退款”不在当前枚举中，因此只核对订单号，报告里标为“部分通过”。其余四题按原标签逐字比较。第五题原标签是“其他”，当前返回“咨询”；这是当前新增分类，不是原项目中的同名类别。报告仍保留 `status=failed` 和原答案 `actual.request_type=咨询`，只增加定义差异说明，不把它改算原口径通过。

抽取入口从原项目的 `/api/extract` 改为当前项目的 `/aftersales/extract`；请求正文仍是 `{"text": "..."}`，判定字段不变。

### 历史对话挖知识

原脚本把 `conversation` 字符串直接交给 `extract_qa`。当前挖掘函数接收 `conversation_id + messages`，脚本只把 `user:` 和 `assistant:` 行转成消息数组，再调用 `app.knowledge.mine._extract_batch`。对话原文、问题和“该抽/不该抽”的期望没有改。每题单独成批，避免样例互相影响。

### 独立召回

原脚本使用原项目 `retrieval.search_knowledge(..., strategy="vector")`。当前使用 `KnowledgeBase.search_with_scores(..., strategy="dense")`，不经过查询理解或重排，只看第一条答案是否包含原期望片段。期望片段保留，但当前索引来自迁移后的知识库，不等同于原项目当时的向量集合；真实结果要按实际知识库解读。

2026-10-29 的真实报告中，`retrieval-04` 首条答案为不支持无理由退货的商品说明，未包含原期望字面 `7`；`retrieval-05` 首条答案为可开票类型说明，未包含原期望字面 `开票`。两题按原首条字面判据保留 `failed`，不按语义改写或补判。

### 工具选择

原脚本走 `/api/agent`，通过工具轨迹判断工具名是否命中期望集合；工具选择只要求集合有交集。当前入口是 `/chat/stream`，脚本从 `tool_start` 事件收集工具名，交集判据不变。

五条样例已改成不可比：

- “退货政策是什么”和“邮费是多少”原来期望 `query_faq`。当前“商品咨询”出口先强制知识检索并过证据闸，注册中心又对知识出口排除 `query_faq`，Agent 不会再选这个工具。
- “买的鞋子能不能退”原来期望 `query_faq`。当前退款售后出口在 Agent 前取订单和政策，绑定工具排除 `query_faq`，不再由 Agent 选这个工具。
- “我要投诉,给我登记一下”原来期望 `create_ticket`。当前投诉出口使用固定话术和两个按钮，不经 Agent；只有分流为人工时才可能绑定 `create_ticket`。
- “iPhone 还有货吗”原来期望 `query_product`。当前商品咨询先强制检索并通过证据闸后才进入 Agent，`query_product` 虽在知识出口白名单内，但当前知识库没有 iPhone 商品知识，证据闸可能先结束；原样例直接测 Agent 选工具，无法公平比较。

以后若要用商品咨询验证 `query_product`，应另建有当前知识覆盖、能稳定过证据闸的商品问法，并按真实路线新建样例；不要复用“iPhone 还有货吗”当作同一口径。

原脚本还会打印 `query_faq` 提取的关键词和是否漏召回；这部分是观察信息，没有进入原通过条件，本脚本也不计分。

### 摘要

前两题保留原判据：长度 20–250 字、关键事实必须出现、寒暄不能留下、摘要里的四位以上数字必须来自原文。当前摘要模型通过 `summary_messages` 和 `SummaryResult.model_validate_json` 调用。

第三题要求“旧摘要里的手机号进入新摘要”。当前设计是逐段追加，旧梗概只作背景，不重写旧段。因此该题不按原判据算通过，只检查新段是否保留本轮订单号 `1001` 和“立柱”，结果记在 `extension_passed`。

## 结果怎么读

- `passed`：按原口径完整通过。
- `partial`：原口径有一项无法比较，其余项通过。
- `not_comparable`：当前实现已改变行为，未计入失败；详情里写明原因。
- `failed`：可比项未通过或调用报错。

`--mode fake` 和 `--mode live` 只要存在 `failed` 就以非零状态退出；数据检查只要样例合法就返回 0。

本脚本接入时没有运行真实模型；2026-10-29 的真实报告由另行授权的运行生成。

## 2026-10-29 真实报告注记

- `data/alignment-acceptance-20261029/auxiliary-http-v1.json`：`extract-05` 的原标签是“其他”，当前返回“咨询”。`status` 仍为 `failed`，原答案和 `request_type_passed=false` 保留；明细新增 `definition_change`，记录原枚举、当前枚举和“新增咨询不改算原口径通过”的说明。`extract` 汇总仍为 3 通过、1 部分、1 失败。
- `data/alignment-acceptance-20261029/auxiliary-v1.json`：`retrieval-04` 和 `retrieval-05` 保留原首条字面判据的 `failed`，未改为通过。
