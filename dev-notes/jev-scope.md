# Jev 独立范围判断正式接入

关联任务：[GitHub #23](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/23)。

## 当时配置

本机 `.env` 已切换到 `INTENT_BACKEND=jev_scope`，正在运行的聊天服务也已加载该后端。其余配置和密钥均保留，配置项与 `.env.example` 一致。示例配置推荐 `jev_scope`；旧环境省略后端配置时继续使用 `chat`。

以上为 2026-10-25 验收时的配置。当前示例配置默认 `chat`，配置说明见[运行指南](../docs/运行指南.md#jev-分类与服务范围判断)。

## 判断规则

一次 Jev 请求包含八类 Choice 和独立范围 Noul，问题定义与 [32 题验证](jev-guards.md) 一致。

| 范围内概率或异常 | 处理 |
| --- | --- |
| 不高于 0.3 | 归“其他”，保留原候选与八类概率供排查 |
| 不低于 0.7 | 使用 Jev 八类结果 |
| 两者之间，或 Jev 调用、解析失败 | 原意图聊天模型复判一次 |
| 复判也失败 | 沿用“其他”固定回复 |

主判和复判各有五秒预算；阶段超时取消对应请求，用户取消直接向上传播。范围分类器负责逐阶段限时，避免外层总限时抢先取消而丢失已取得的主判用量。每轮累计两阶段可取得的 token 用量一次。

2026-11-07 起，每阶段预算由 `INTENT_TIMEOUT_SECONDS` 设置，默认 5 秒。

`INTENT_MODEL` 指定原模型复判，留空复用 `LLM_MODEL`。原有 `chat`、`jev` 模式继续可用。指代消解、查询扩写、主力 Agent、八类到五个出口的映射，以及退款选单、暂停恢复和表单建单路径保持原样。切回原方案：将 `INTENT_BACKEND` 改为 `chat` 并重启应用。

trace 保存范围概率、原候选、采用或拦截原因、复判模型和主判错误；`intent_confidence_source` 区分 Choice 分数、范围外概率和聊天复判分数。真实评估的前置探测遇到 Jev 主判错误时停止，即使聊天复判成功也不把主判当作可用。

## 验收结果

- `uv run pytest -q`：526 项通过。覆盖范围门槛、店内商品反例、一次复判、协议错误、两阶段超时与取消、用量累计、真实聊天接口及退款暂停恢复。
- `uv run python -m compileall -q app scripts`：通过。
- `NODE_PATH=/tmp/mewhelp-playwright-ci/node_modules node --test --test-concurrency=1 --test-timeout=30000 tests/browser/*.cjs`：6 项通过，12.8 秒。并行首轮的评估页收尾等待过长，串行限时回归通过。
- 三条真实分类请求均符合预期：问候归“闲聊”；本店月球造型猫窝退货归“退款退货”；其他宠物店换货归“其他”。后者原候选为“售后”，范围内概率 0.04，正确拦截。
- 正在运行的 `http://127.0.0.1:8000` 聊天接口完成一次“你好”请求，收到 `session → token → done`；只读检查点确认后端为 `jev_scope`，范围内概率 0.99，未复判。

这次只做三条分类与一次聊天接入验收，没有重跑完整测评或改写历史报告。[分类验收](../.scratch/jev-scope-acceptance/20261025-194157/report.json)、[运行中服务验收](../.scratch/jev-scope-acceptance/20261025-194157/running-server.json)、[验收脚本](../.scratch/jev-scope-acceptance/20261025-194157/run.py)。

## 已知边界

沿用已测问题与 0.3/0.7 门槛。范围不明确时交原模型复判，仍可能把外卖配送误判成店内物流；该个案保留在历史验证中。本次没有增加澄清节点。
