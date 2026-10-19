# MewHelp AI 智能客服

面向电商售后场景的智能客服。第一章跑通纯对话：流式回复、多轮上下文、售后信息结构化提取，并提供一个可直接使用的聊天页。

完整的长期产品设计见 [docs/产品设计.md](docs/产品设计.md)。

## 这一章能做什么

启动服务后，浏览器打开 `http://127.0.0.1:8000/`，就能直接和售后客服对话。回复会逐字出现，追问会沿用当前会话。

也可以用一条 curl 命令发消息，看到客服逐 token 回复：

```text
event: session
data: {"session_id":"8f0c..."}

event: token
data: {"content":"你"}

event: token
data: {"content":"好"}

event: done
data: {}
```

同一会话再发一条消息，会带上上一轮的问题和回答。另有一个提取接口，把售后描述整理成固定字段的 JSON。

## 快速开始

需要 [uv](https://docs.astral.sh/uv/)。仓库的 `.python-version` 指定 Python 3.12，`uv sync` 会自动选用。

```bash
uv sync
cp .env.example .env
# 编辑 .env，填入上游地址、模型名和密钥
uv run uvicorn app.main:app --reload --port 8000
```

在浏览器打开 `http://127.0.0.1:8000/`。左侧可以开新对话，空状态和快捷问题都能直接发起一轮售后咨询。

另一个终端确认服务已启动：

```bash
curl -s http://127.0.0.1:8000/health
# {"status":"ok"}
```

## 接入不同的模型

应用只使用 OpenAI Chat Completions 协议，切换上游只需要改 `.env`。

| 上游 | `LLM_BASE_URL` 示例 | `STRUCTURED_OUTPUT_METHOD` | 说明 |
| --- | --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | `json_schema` 或 `function_calling` | 填账号可用的模型名 |
| DeepSeek | `https://api.deepseek.com/v1` | `function_calling` | 兼容接口不支持 `json_schema` |
| Claude | `https://api.anthropic.com/v1` | `function_calling` | 使用 Anthropic 的 OpenAI 兼容入口，模型名以账号可用列表为准 |
| Ollama | `http://127.0.0.1:11434/v1` | `function_calling` | 密钥可填任意非空值；提取功能需要模型支持工具调用 |

默认 `function_calling` 在四家上覆盖最广。如果上游支持原生 JSON Schema，可以改成 `json_schema` 获得更严格的约束。

这里的 `function_calling` 只用于让模型按 schema 返回字段，不接入任何业务工具，也不是 Agent 循环。

推理强度通过 `LLM_REASONING_EFFORT` 设置，可选 `low`、`medium`、`high`，默认 `medium`。应用会把它作为 `reasoning_effort` 随 Chat Completions 请求发送，让支持推理的模型使用中等思考预算；上游是否接受该字段以兼容接口能力为准。

## 三条验收命令

以下命令假设服务运行在本机 `8000` 端口。

**1. 看到流式回复**

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"我买的卫衣小了，可以换吗？","session_id":"demo-1"}'
```

终端里会连续出现 `event: token` 和 `data: {"content":"…"}`，最后是 `event: done`。

**2. 第二轮接上第一轮**

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"那换货需要自己付运费吗？","session_id":"demo-1"}'
```

第二轮使用同一个 `session_id`，客服会知道「那」指的是上一轮的卫衣。不传 `session_id` 时，服务会在第一个 `session` 事件里返回新 ID。

**3. 拿到售后结构化 JSON**

```bash
curl -s http://127.0.0.1:8000/aftersales/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"订单 1001 的卫衣小了，我想换大一码，最好这周就能寄到"}'
```

返回：

```json
{
  "order_id": "1001",
  "request_type": "换货",
  "expected_solution": "换大一码，并希望本周内寄到"
}
```

描述里没提到的信息返回 `null`，模型不会补猜。

## 浏览器验收

1. 打开 `http://127.0.0.1:8000/`，输入“我买的卫衣小了，想换大一码”。
2. 发送后观察客服回复逐字出现，结束后输入框恢复可用。
3. 追问“那换货需要自己付运费吗？”，回复应继续围绕上一轮的卫衣换货。
4. 点击“开新对话”后，页面清空，下一条消息从全新会话开始。

聊天页与接口同源，不需要额外启动前端服务。页面请求失败或流内返回错误时，会在当前回复下方显示重试提示。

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
| `done` | 一轮回复正常结束 |
| `error` | 上游失败，流结束，可重试 |

`message` 为空返回 422。

### `POST /aftersales/extract`

请求体：`{"text": "售后描述"}`。返回 `order_id`、`request_type`、`expected_solution` 三个字段。`request_type` 固定为：退货退款、仅退款、换货、补发、维修、投诉、咨询、其他。模型输出不符合约定格式时返回 502。

### `GET /health`

返回 `{"status":"ok"}`，不调用模型。

## 开发与测试

```bash
uv run pytest -q
```

测试用假模型替换真实上游，不需要网络和密钥。覆盖流式事件顺序、多轮上下文、会话隔离、失败轮不写入历史、token 预算裁剪、结构化提取、参数校验和聊天页静态资源。

项目结构：

```text
app/
  config.py      # .env 配置与启动校验
  model.py       # 唯一的模型构造入口，也是测试接缝
  prompts.py     # 客服 System Prompt 与提取 Prompt
  sessions.py    # 进程内会话历史
  services.py    # 历史裁剪与流式调用
  schemas.py     # 请求体和结构化输出模型
  routes.py      # HTTP 接口与 SSE 事件
  factory.py     # 应用装配
  main.py        # uvicorn 入口
  web/           # 零构建聊天页（HTML、CSS、JavaScript）
tests/
docs/
dev-notes/
.scratch/ch01/   # 需求规范、实现计划和任务卡
```

## 本章边界

- 会话保存在进程内存，聊天页刷新后从新会话开始，服务重启后清空；持久化留到 LangGraph checkpointer 阶段。
- 不包含工具调用、订单查询、RAG、知识库和转人工工单。
- 服务没有认证和限流，只在本机或可信内网运行。

## 文档

- [需求规范](.scratch/ch01/spec.md)
- [实现计划](.scratch/ch01/plan.md)
- [聊天页规格](.scratch/ch01-web/spec.md)
- [开发记录](dev-notes/ch01.md)
