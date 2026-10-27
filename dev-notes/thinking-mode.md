# 思考模式配置

任务：[Issue #32](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/32)。

在 `.env` 设置 `LLM_REASONING_EFFORT=none`，重启应用即可关闭 DeepSeek 思考模式。聊天、意图聊天模型和后台摘要共用此项，独立 Jev 分类器不受影响。

| 配置值 | 请求参数 |
| --- | --- |
| `none` | `extra_body={"thinking":{"type":"disabled"}}`，省略 `reasoning_effort` |
| `low`、`medium`、`high` | 原值传入 `reasoning_effort`，不额外设置思考开关 |

默认值仍为 `medium`。其他上游使用 `none` 时，也需支持上述 DeepSeek 兼容开关。参数依据：[DeepSeek 思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)。

`app/config.py` 校验配置值，`app/model.py` 统一生成模型参数。`tests/test_model.py` 覆盖 `.env` 读取，以及三类模型在四种配置下经 OpenAI SDK 发出的 HTTP 请求；HTTP 使用模拟传输，不调用真实模型。

验收命令：

```bash
uv run pytest -q
uv run python -m compileall -q app mcp_servers scripts evaluations
git diff --check
```
