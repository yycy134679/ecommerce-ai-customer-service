# 思考模式配置

任务：[Issue #32](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/32)。

在 `.env` 设置 `LLM_REASONING_EFFORT=none`，重启应用即可关闭思考。聊天、意图聊天模型和后台摘要共用此项，独立 Jev 分类器不受影响。关闭参数按实际模型名选择：Qwen 系列用 `enable_thinking=false`，其他上游沿用 DeepSeek 的 `thinking.type=disabled`。

| 配置值 | 请求参数 |
| --- | --- |
| `none`（Qwen 模型） | `extra_body={"enable_thinking": false}`，省略 `reasoning_effort` |
| `none`（其他模型） | `extra_body={"thinking":{"type":"disabled"}}`，省略 `reasoning_effort` |
| `low`、`medium`、`high` | 原值传入 `reasoning_effort`，不额外设置思考开关 |

默认值仍为 `medium`。后来指代消解改为固定关闭思考，不再跟随 `LLM_REASONING_EFFORT`；主力 Agent、意图聊天分类、查询扩写和摘要仍使用该配置。模型名包含 `qwen`（不区分大小写）时走 Qwen 开关；其余走上游兼容开关，需要上游支持该字段。摘要模型和意图模型按各自实际模型名判断。参数依据：[DeepSeek 思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/) 和 [Qwen 思考模式](https://platform.qianwenai.com/docs/developer-guides/text-generation/thinking)。

`app/config.py` 校验配置值，`app/model.py` 统一生成模型参数。`tests/test_model.py` 覆盖 `.env` 读取，以及聊天、意图、摘要三类模型在四种强度下经 OpenAI SDK 发出的 HTTP 请求；同时覆盖 Qwen 与非 Qwen 的关闭参数。HTTP 使用模拟传输，不调用真实模型。

验收命令：

```bash
uv run pytest -q
uv run python -m compileall -q app mcp_servers scripts evaluations
git diff --check
```
