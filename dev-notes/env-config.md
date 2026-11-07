# 环境配置分组

任务：[Issue #33](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/33)。

`.env.example` 和本机 `.env` 按聊天模型、意图分流、存储、嵌入与向量库、知识检索、工具、上下文与摘要、评估、观测、历史挖掘、兼容项分组。

- `LLM_REASONING_EFFORT=none` 关闭思考：Qwen 模型用 `enable_thinking=false`，其他上游用 DeepSeek 兼容的 `thinking.type=disabled`；结构化输出方式需与思考开关和上游能力匹配。
- `INTENT_BACKEND=jev_scope` 或 `jev` 需要独立的 `JEV_API_KEY`；选择 `chat` 可只使用聊天模型。
- `EVIDENCE_CONFIDENCE_THRESHOLD` 显式留空使用旧分数闸，省略该配置项则使用代码内置校准值。
- `TOOL_TIMEOUT_SECONDS` 控制本地工具；MCP 工具发现和执行使用 `MCP_TOOL_TIMEOUT_SECONDS`。
- `HISTORY_MAX_TOKENS` 只保留兼容读取；三层上下文使用独立预算配置。
- `INTENT_SMALL_MODEL` 和 `INTENT_CONF_THRESHOLD` 为预留项；`INTENT_MODE` 只接受 `accuracy`。

示例增加 `RAG_EVAL_DIR`。本机配置缺项使用代码默认值补齐，保留既有密钥、地址、模型、阈值和兼容项。修改配置值后需重启应用；同名系统环境变量优先于 `.env`。
