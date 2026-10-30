# 会话摘要评估

`samples.jsonl` 有 5 条离线样例，覆盖订单号、手机号、商品、明确诉求和未解决问题，也包含“上一段梗概 + 新对话”的跨滑窗样例。标准答案只来自样例里出现过的信息。

默认命令只读取样例并检查记录在文件里的示例输出，不加载 `.env`、不构造模型、不联网：

```bash
uv run python -m evaluations.summaries.evaluate
```

真实模型评估会调用 `app/model.py` 的 `build_summary_model`，用 `app.services.summary.summary_messages` 组装输入；该函数使用 `SUMMARY_PROMPT`。它会联网并产生费用，必须显式加开关，并使用新的报告路径：

```bash
uv run python -m evaluations.summaries.evaluate \
  --allow-real-model \
  --output data/summary-eval/ch07-real-20261025.json
```

脚本用 `SummaryResult.model_validate_json` 校验字段和类型，再检查以下五项：

- 输出必须是一个严格 JSON 对象，且只有字符串字段 `summary`。
- 不得出现样例之外的订单号、手机号或明确列出的商品名。
- 每条关键事实都要保留；商品、订单、电话、诉求和未解决事项均已标注。
- `summary` 长度必须在样例规定范围内。
- 检查器按固定词表匹配问候语：你好、您好、亲爱的、感谢您咨询、谢谢咨询、很高兴为您服务、欢迎咨询；词表外的致谢或客套话不会判失败。

报告同时给出逐项通过率和失败原因。已有输出文件不会被覆盖；任一评分项失败或模型调用失败时，退出码为 1。

2026-10-25 的真实模型运行结果见[第七章开发记录](../../dev-notes/ch07.md#摘要评估)。
