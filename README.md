# MewHelp AI 智能客服

面向电商售后场景的智能客服。当前完成第二章：客服在聊天里自己决定调用业务工具，查订单、查商品、查物流、查常见问题、建人工工单；工具结果回灌给模型组织回答，页面气泡显示本轮调用了什么。

完整的长期产品设计见 [docs/产品设计.md](docs/产品设计.md)。

## 这一章能做什么

打开聊天页问“订单 1001 的物流到哪了”，会依次发生：

1. 气泡里出现徽章「正在查物流…」。
2. 后端执行查物流工具，拿到订单 1001 的物流状态。
3. 徽章变成「查物流 · 1001」，客服根据工具结果逐字回答。

政策问题会查常见问题表；顾客要求转人工时，会真的写入一张工单并在回答里告知工单号。每轮对话的用户消息、工具调用申请、工具结果和最终回答都写入 MySQL。

## 快速开始

需要 [uv](https://docs.astral.sh/uv/) 和 Docker。

```bash
uv sync
cp .env.example .env
# 编辑 .env：填入 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL，
# 并确认 DATABASE_URL 与下面的 compose 配置一致

docker compose up -d --wait
uv run alembic upgrade head
uv run python -m app.db.seed
uv run uvicorn app.main:app --reload --port 8000
```

浏览器打开 http://127.0.0.1:8000/ 。订单、商品和物流工具可按编号查询演示数据（例如订单 1001），FAQ 表有 12 条常见问题。

检查服务：

```bash
curl -s http://127.0.0.1:8000/health
# {"status":"ok"}
```

## 接入不同的模型

应用只使用 OpenAI Chat Completions 协议，切换上游只需要改 `.env`。本章的工具调用依赖上游支持 `tools`，Ollama 需要选用支持工具调用的模型。

| 上游 | `LLM_BASE_URL` 示例 | `STRUCTURED_OUTPUT_METHOD` | 说明 |
| --- | --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | `json_schema` 或 `function_calling` | 填账号可用的模型名 |
| DeepSeek | `https://api.deepseek.com/v1` | `function_calling` | 支持工具调用；不识别被禁止的工具调用，因此第二次回答不绑定工具 |
| Claude | `https://api.anthropic.com/v1` | `function_calling` | 使用 Anthropic 的 OpenAI 兼容入口 |
| Ollama | `http://127.0.0.1:11434/v1` | `function_calling` | 密钥可填任意非空值；模型必须支持工具调用 |

推理强度通过 `LLM_REASONING_EFFORT` 设置，可选 `low`、`medium`、`high`，默认 `medium`。

## 验收命令

以下命令假设服务运行在本机 `8000` 端口，并已写入演示数据。

**1. 查物流并看到工具徽章**

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"订单 1001 的物流到哪了"}'
```

流里依次出现 `session`、`tool_start`（name 为 `query_logistics`）、`tool_end`、多个 `token` 和 `done`。浏览器里的徽章最终显示「查物流 · 1001」。

**2. 查常见问题**

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"退货政策是什么"}'
```

模型调用 `query_faq`，关键词通常是「退货」或「退货政策」，回答依据 FAQ 表中的条目。

**3. 复现关键词漏召回**

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"邮费是多少"}'
```

演示库只写「运费」，不出现「邮费」，因此 `query_faq` 返回空列表。预期结果是客服说明没查到并建议转人工。实测中模型会原样传入「邮费」；如果换成同义词也能查到，说明模型改了关键词，应以徽章和 `messages` 表中记录的参数为准。

**4. 结构化提取（第一章能力，仍可用）**

```bash
curl -s http://127.0.0.1:8000/aftersales/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"订单 1001 的卫衣小了，我想换大一码，最好这周就能寄到"}'
```

## 浏览器验收

1. 打开 http://127.0.0.1:8000/ ，输入“订单 1001 的物流到哪了”。先出现「正在查物流…」，随后变成「查物流 · 1001」，回答包含承运商、运单号、当前位置和预计送达时间。
2. 追问“那它什么时候能到”，客服会沿用上一轮的物流结果，不会重新调用工具。
3. 点“开新对话”，问“退货政策是什么”，徽章显示「查常见问题 · 退货」或「查常见问题 · 退货政策」，回答依据 FAQ 条目。
4. 再点“开新对话”，问“邮费是多少”，徽章显示「查常见问题 · 邮费」，回答说明没找到相关规定。
5. 问“我要转人工，订单 1001 的退款一直没处理”，徽章会出现「查订单」和「建工单」，回答里带 `TK` 开头的工单号。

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
| `tool_end` | `{id, name, ok, attempts}`，工具执行结束 |
| `done` | 一轮回复正常结束 |
| `error` | 模型或数据库失败，流结束，可重试 |

`message` 为空返回 422。传不存在的 `session_id` 时，以该 ID 新建会话。

### `POST /aftersales/extract`

请求体 `{"text": "售后描述"}`，返回 `order_id`、`request_type`、`expected_solution`。`request_type` 固定为：退货退款、仅退款、换货、补发、维修、投诉、咨询、其他。模型输出不符合约定格式时返回 502。

### `GET /health`

返回 `{"status":"ok"}`，不调用模型。

## 数据表

| 表 | 内容 |
| --- | --- |
| `faq` | 常见问题、答案、分类 |
| `conversations` | 会话壳：会话 ID、用户、处理状态、创建时间 |
| `messages` | 消息流水：user / assistant / tool，含工具调用申请和 `tool_call_id` |
| `tickets` | 工单号、关联会话、问题描述、类型、状态、创建时间 |

表结构由 Alembic 管理；`python -m app.db.seed` 可重复执行，不会重复插入演示数据。

## 开发与测试

```bash
uv run pytest -q
```

测试用假模型和临时 SQLite，不需要网络、密钥或 Docker。覆盖无工具对话、单工具和多工具、参数校验、未知工具、超时重试、单轮最多 3 个工具、FAQ 命中与空结果、工单写入、重启后接续、裁剪保留工具调用对，以及聊天页资源。

项目结构：

```text
app/
  api/           # 路由与依赖
  services/      # 一轮对话编排、提取、裁剪
  repositories/  # 会话、消息、FAQ、工单读写
  tools/         # 五个 @tool 工具、注册表、执行器
  db/            # 模型、引擎、Alembic 配套、演示数据
  web/           # 零构建聊天页
  config.py      # .env 配置与启动校验
  model.py       # 唯一的模型构造入口
  prompts.py     # 客服 System Prompt 与提取 Prompt
  factory.py     # 应用装配
  main.py        # uvicorn 入口
migrations/      # Alembic 迁移
compose.yaml     # MySQL 8.4
tests/
docs/
dev-notes/
.scratch/ch01/   # 第一章 spec、计划、任务卡
.scratch/ch01-web/   # 第一章聊天页 spec、计划
.scratch/ch02/   # 第二章 spec、计划、任务卡
```

## 本章边界

- 每轮只做一次“选工具 → 执行 → 组织回答”，不进入多轮 Agent Loop。
- 订单、商品、物流工具返回按编号生成的演示数据，不接真实业务 API。
- 页面刷新后仍从空白对话开始；聊天记录只写入数据库，本章不提供读取历史接口。
- FAQ 只做关键词 LIKE，不做向量检索、同义词扩展或带引用回答。
- 服务没有认证和限流，只在本机或可信内网运行。
- 业务工具当前用 LangChain 的 `@tool` 写在后端进程内；产品设计中的 MCP 接入留到后续章节。

## 文档

- [第二章需求规范](.scratch/ch02/spec.md)
- [第二章实现计划](.scratch/ch02/plan.md)
- [第二章开发记录](dev-notes/ch02.md)
- [第一章需求规范](.scratch/ch01/spec.md)
- [第一章聊天页需求规范](.scratch/ch01-web/spec.md)
- [第一章聊天页实现计划](.scratch/ch01-web/plan.md)
- [第一章开发记录](dev-notes/ch01.md)

