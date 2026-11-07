# 浏览器自动回归与真实评估前置探测

关联任务：[GitHub #19](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/19)。

## 已实现

- 现有 `check` 工作流安装 Playwright 1.62.1、Chrome 和系统依赖，再运行 `node --test tests/browser/*.cjs`。沿用六项离线场景，不引入生产前端构建步骤，也不调用真实模型。
- `evaluate_intents --live` 在同一个事件循环中，先用生产分类器处理一次“你好”。模型工厂、分类模型选择、结构化输出方式和分类超时沿用生产配置。
- 探测失败时不执行标注集，退出码为 1；终端显示原因，JSON 失败报告使用 `status="preflight_failed"` 与 `error`，不写准确率。探测成功后按原流程评估，探测不计入指标。
- 默认数据检查、`--dry-run`、历史数据集和成功报告结构保持原用法。已有输出文件在任何模型调用前就被拒绝覆盖。

## 本机验收

| 检查 | 结果 |
| --- | --- |
| `uv run pytest -q` | 417 passed |
| 固定 Playwright 1.62.1 执行现有浏览器测试 | 6 passed |
| 前置探测测试 | 连接失败、HTTP 400、不合法置信度与标签均停止；超时会取消请求；成功探测不计入指标；离线入口不构造真实模型 |
| 编译、JavaScript 语法与 `git diff --check` | 通过 |
| 工作流 YAML | 可解析，浏览器命令已加入 `check` 作业 |

本次使用假模型验证探测行为，没有重新调用真实模型或改写第六章历史报告与截图。

## GitHub Actions

2026-10-25 推送 `40705eb` 后，[check 运行 40167618686](https://github.com/yycy134679/ecommerce-ai-customer-service/actions/runs/40167618686) 在 Ubuntu 24.04、Node.js 22 上通过：pytest 417 passed，六项浏览器场景 6 passed，编译与语法检查通过。验收完成，关闭 #19。
