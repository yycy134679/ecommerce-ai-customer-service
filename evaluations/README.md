# 用 300 个问题对比四种策略

打开 http://localhost:8000/rag-eval 查看报告。题集、章节组、评分单元及冲突说明见 [pet300](pet300/README.md)。页面与 CLI 共用评估引擎；新建运行会调用真实模型并产生费用，需要先取得用户授权。

页面默认“检索 + 生成评估”，CLI 默认只跑检索，传 `--mode end_to_end` 才增加混合重排生成与裁判。生成段使用独立的证据回答流程，与当前聊天图的区别、历史运行进度和续跑条件见 [评估与验收](../docs/评估与验收.md#rag-检索与生成质量评估)。

用 `--ids B1` 运行单题，用 `--buckets B_model` 运行一个桶，用 `--resume RUN_ID` 继续同一配置的运行。结果保存在 `data/rag-eval`，页面可导出逐题 JSON 和分桶 Markdown 报告。

`dataset.json` 和 `corpus/` 是上一轮 20 题演示材料，保留供历史记录引用。当前入口只使用 pet300 和运行时在线知识快照，不续跑旧评估。

第九章的 `eval-flywheel` 命令复用同一评估引擎，完整成功后将汇总写入 MySQL `eval_runs`，在 `/observability` 展示趋势。`calibrate-confidence` 使用 pet300-v2 的拒答标记校准聊天证据闸，不修改原标注和历史评估；命令、定时配置与续跑方式见 [第九章运行说明](../docs/运行指南.md#观测与数据飞轮)。

意图分流、指代补全和退款扩写使用独立标注集与脚本，见[意图评估说明](intents/README.md)。
