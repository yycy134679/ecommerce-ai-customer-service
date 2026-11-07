# Jev 意图分类接入

关联任务：[GitHub #20](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/20)。

## 分类切换

`INTENT_BACKEND` 默认 `chat`。原聊天模型、`INTENT_MODEL` 的选择方式、分类提示词、八类意图和五个固定出口保持原样。设为 `jev` 时，集中模型工厂构造独立 Jev 分类器，使用 `JEV_API_KEY`、`JEV_BASE_URL` 和固定版本 `JEV_MODEL`。切回 `chat` 并重启即可恢复原分类方式。

聊天与 Jev 分类器共用异步分类契约。分类节点传入指代消解后的完整问题及受限近期对话，校验结果后决定业务出口。Jev 只分类，指代消解、查询扩写和主力 Agent 继续使用原聊天模型。

Jev 通过 OpenRouter 的 `/api/alpha/decisions` 接口回答一个八选一的 `Choice` 问题。适配器校验类别、置信度、八类概率和最高概率选项，允许服务增加无关元数据。响应缺少有效用量时保留本轮已有总量，不编造 token；有用量时只累加一次。

## 异常与诊断

启动时仅检查本地配置。默认模式无需 Jev 密钥；Jev 模式缺少密钥、模型名为空或地址无效时明确报错。地址不接受内嵌凭证、查询参数或片段。

分类超时、连接失败、HTTP 错误、无效 JSON 或非法决策统一归“其他”，记录失败状态并走原固定话术。正常识别为“其他”属于成功分类。请求不自动重试，不调用聊天模型复判；取消会向上传播，客户端随请求关闭。

trace 和评估个案中的 `classification_diagnostics` 保存后端、请求模型、可取得的实际模型、类别概率、耗时和费用。概率与费用按服务响应记录，置信度只用于诊断。每轮开始时清空上一轮诊断，Jev 错误不携带上游响应正文或密钥。

## 离线验收

2026-10-25 本机结果：

| 检查 | 结果 |
| --- | --- |
| `uv run pytest -q` | 472 passed，含新增 55 项 Jev 测试 |
| `NODE_PATH=/tmp/mewhelp-playwright-ci/node_modules node --test tests/browser/*.cjs` | 6 passed；Playwright 1.62.1 与本机 Chrome |
| `uv run python -m compileall -q app scripts` | 通过 |
| `node --check app/web/app.js` | 通过 |
| `uv run python -m scripts.evaluate_intents` | 60 条标注数据检查通过，无真实请求 |
| `uv run python -m scripts.evaluate_intents --dry-run` | 固定假模型演练完成，结构化结果可解析率 100%，扩写恰好三条比例 100% |
| `git diff --check` | 通过 |

新增测试通过生产模型工厂、分类节点、聊天接口和评估入口运行真实 Jev 适配器，仅在 HTTP 传输处模拟服务。覆盖八类分流、独立凭证和地址、低置信度记录、配置错误、HTTP 与解析失败、用量累计、超时取消、跨轮诊断重置、意图切换、前置探测和报告保护。

聊天流程覆盖固定话术、投诉、商品知识、业务数据以及退款暂停恢复。退款恢复不重复分类，扩写和回答仍由原模型处理，只有顾客提交表单才创建退款工单。原聊天分类提示词与接入前逐字一致。

固定假模型按预设顺序返回类别，演练准确率不是模型效果指标。Jev 中文准确率、真实服务可用性、实际耗时和费用尚待授权真实模型评估。本次未修改本机 `.env`、知识库、标注和历史评估报告。
