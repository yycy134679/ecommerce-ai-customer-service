# 用 300 个问题对比四种策略

打开 http://localhost:8000/rag-eval ，或运行 `uv run python -m app.rag_eval.cli`。两者共用引擎，使用真实模型并产生费用。题集、章节组、评分单元及冲突说明见 [pet300](pet300/README.md)。

评估目前按用户要求暂停，查看历史报告即可；再次调用模型需先取得用户授权。暂停进度及新建运行要求见 [README](../README.md#四策略评估)。

用 `--ids B1` 运行单题，用 `--buckets B_model` 运行一个桶，用 `--resume RUN_ID` 继续同一配置的运行。结果保存在 `data/rag-eval`，页面可导出逐题 JSON 和分桶 Markdown 报告。

`dataset.json` 和 `corpus/` 是上一轮 20 题演示材料，保留供历史记录引用。当前入口只使用 pet300 和运行时在线知识快照，不续跑旧评估。
